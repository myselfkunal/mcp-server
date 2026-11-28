# Copyright The Kubeflow Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Read-only discovery tools for the Model Registry."""

import logging
from typing import Any

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.types import ToolError, ToolResponse
from kubeflow_mcp.hub.api._common import (
    DEFAULT_LIMIT,
    call_with_auth_retry,
    map_exception,
    resolve_limit,
    validate_name,
)
from kubeflow_mcp.hub.types import (
    serialize_model_artifact,
    serialize_model_version,
    serialize_registered_model,
)

logger = logging.getLogger(__name__)

MIN_COMPARE_VERSIONS = 2
MAX_COMPARE_VERSIONS = 5


def _not_found(label: str, name: str) -> ToolError:
    return ToolError(error=f"{label} '{name}' not found", error_code=ErrorCode.RESOURCE_NOT_FOUND)


def list_registered_models(limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
    """List registered models in the Model Registry.

    Args:
        limit: Maximum models to return (1-500, default 50).

    Returns:
        dict: ``models`` list, plus ``count`` and ``truncated``.
    """
    bounded = resolve_limit(limit)
    if isinstance(bounded, ToolError):
        return bounded.model_dump()

    try:
        models: list[dict[str, Any]] = []
        truncated = False

        def collect(client: Any) -> None:
            nonlocal truncated
            models.clear()
            # Listing methods are generator functions: the call returns without
            # raising and the error surfaces on the first next(), so the error
            # handling has to wrap the iteration rather than the call.
            for model in client.list_models():
                if len(models) >= bounded:
                    truncated = True
                    break
                models.append(serialize_registered_model(model))

        call_with_auth_retry(collect)

        return ToolResponse(
            data={"models": models, "count": len(models), "truncated": truncated}
        ).model_dump()
    except Exception as e:
        return map_exception(e, "list_registered_models").model_dump()


def get_registered_model(name: str) -> dict[str, Any]:
    """Get a registered model, including its custom properties.

    Args:
        name: Registered model name.

    Returns:
        dict: ``model`` with name, id, owner, state, description and
        ``custom_properties``.
    """
    name_err = validate_name(name, "name")
    if name_err:
        return name_err.model_dump()

    try:
        model = call_with_auth_retry(lambda c: c.get_model(name))
    except ValueError:
        return _not_found("Registered model", name).model_dump()
    except Exception as e:
        return map_exception(e, f"get_registered_model({name})").model_dump()

    if model is None:
        return _not_found("Registered model", name).model_dump()

    return ToolResponse(data={"model": serialize_registered_model(model)}).model_dump()


def list_model_versions(name: str, limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
    """List versions of a registered model.

    Args:
        name: Registered model name.
        limit: Maximum versions to return (1-500, default 50).

    Returns:
        dict: ``model``, ``versions`` list, ``count`` and ``truncated``.
    """
    name_err = validate_name(name, "name")
    if name_err:
        return name_err.model_dump()

    bounded = resolve_limit(limit)
    if isinstance(bounded, ToolError):
        return bounded.model_dump()

    try:
        versions: list[dict[str, Any]] = []
        truncated = False

        def collect(client: Any) -> None:
            nonlocal truncated
            versions.clear()
            for version in client.list_model_versions(name):
                if len(versions) >= bounded:
                    truncated = True
                    break
                versions.append(serialize_model_version(version))

        call_with_auth_retry(collect)

        return ToolResponse(
            data={
                "model": name,
                "versions": versions,
                "count": len(versions),
                "truncated": truncated,
            }
        ).model_dump()
    except ValueError:
        return _not_found("Registered model", name).model_dump()
    except Exception as e:
        return map_exception(e, f"list_model_versions({name})").model_dump()


def get_model_version(name: str, version: str) -> dict[str, Any]:
    """Get one version of a registered model, with its artifact.

    The artifact lookup is folded in rather than exposed as a separate tool:
    the URI, format and storage fields are what a caller needs in order to
    serve the model, and they are useless without the version metadata.

    Args:
        name: Registered model name.
        version: Version string.

    Returns:
        dict: ``model``, ``version`` details and ``artifact`` (may be ``None``
        when the version has no artifact or the lookup failed).
    """
    for value, label in ((name, "name"), (version, "version")):
        err = validate_name(value, label)
        if err:
            return err.model_dump()

    try:
        model_version = call_with_auth_retry(lambda c: c.get_model_version(name, version))
    except ValueError:
        return _not_found(f"Version '{version}' of model", name).model_dump()
    except Exception as e:
        return map_exception(e, f"get_model_version({name}, {version})").model_dump()

    if model_version is None:
        return _not_found(f"Version '{version}' of model", name).model_dump()

    artifact: dict[str, Any] | None = None
    try:
        raw_artifact = call_with_auth_retry(lambda c: c.get_model_artifact(name, version))
        if raw_artifact is not None:
            artifact = serialize_model_artifact(raw_artifact)
    except Exception as e:
        # The version itself is still useful, so a failed artifact lookup
        # downgrades to a null artifact rather than failing the whole call.
        logger.warning("artifact lookup for %s/%s failed: %s", name, version, e)

    return ToolResponse(
        data={
            "model": name,
            "version": serialize_model_version(model_version),
            "artifact": artifact,
        }
    ).model_dump()


def compare_model_versions(name: str, versions: list[str]) -> dict[str, Any]:
    """Compare 2 to 5 versions of one registered model side by side.

    The SDK has no comparison method, so this reads each version and its
    artifact and computes the differences itself. It compares versions of a
    single model; comparing across different models is out of scope.

    Args:
        name: Registered model name.
        versions: 2 to 5 version strings.

    Returns:
        dict: ``model``, per-version ``summaries``, and ``differences`` listing
        the fields and custom-property keys whose values differ.
    """
    name_err = validate_name(name, "name")
    if name_err:
        return name_err.model_dump()

    if not isinstance(versions, list):
        return ToolError(
            error="versions must be a list of version strings",
            error_code=ErrorCode.VALIDATION_ERROR,
        ).model_dump()

    unique = list(dict.fromkeys(versions))
    if len(unique) != len(versions):
        return ToolError(
            error="versions must not contain duplicates",
            error_code=ErrorCode.VALIDATION_ERROR,
        ).model_dump()
    if not MIN_COMPARE_VERSIONS <= len(versions) <= MAX_COMPARE_VERSIONS:
        return ToolError(
            error=(
                f"versions must contain between {MIN_COMPARE_VERSIONS} and "
                f"{MAX_COMPARE_VERSIONS} entries, got {len(versions)}"
            ),
            error_code=ErrorCode.VALIDATION_ERROR,
        ).model_dump()
    for value in versions:
        err = validate_name(value, "version")
        if err:
            return err.model_dump()

    summaries: dict[str, dict[str, Any]] = {}
    for value in versions:
        result = get_model_version(name, value)
        if not result.get("success"):
            return result
        summaries[value] = {
            "version": result["data"]["version"],
            "artifact": result["data"]["artifact"],
        }

    compared_fields = ("state", "description", "author")
    differences: dict[str, dict[str, Any]] = {}

    for field in compared_fields:
        values = {v: summaries[v]["version"].get(field) for v in versions}
        if len({str(x) for x in values.values()}) > 1:
            differences[field] = values

    artifact_fields = ("uri", "model_format_name", "model_format_version")
    for field in artifact_fields:
        values = {
            v: (summaries[v]["artifact"] or {}).get(field) if summaries[v]["artifact"] else None
            for v in versions
        }
        if len({str(x) for x in values.values()}) > 1:
            differences[f"artifact.{field}"] = values

    prop_keys: set[str] = set()
    for value in versions:
        prop_keys.update(summaries[value]["version"].get("custom_properties", {}))
    for key in sorted(prop_keys):
        values = {
            v: summaries[v]["version"].get("custom_properties", {}).get(key) for v in versions
        }
        if len({str(x) for x in values.values()}) > 1:
            differences[f"custom_properties.{key}"] = values

    return ToolResponse(
        data={
            "model": name,
            "versions": versions,
            "summaries": summaries,
            "differences": differences,
            "identical": not differences,
        }
    ).model_dump()
