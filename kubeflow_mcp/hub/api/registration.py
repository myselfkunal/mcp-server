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

"""Registration tools for the Model Registry."""

import logging
from collections.abc import Callable
from typing import Any

from kubeflow_mcp.common import utils as mcp_utils
from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.types import PreviewResponse, ToolError, ToolResponse
from kubeflow_mcp.common.utils import MCP_MANAGED_LABEL, MCP_MANAGED_VALUE
from kubeflow_mcp.core.policy import get_effective_persona
from kubeflow_mcp.hub.api._common import (
    call_with_auth_retry,
    call_write,
    map_exception,
    validate_name,
    validate_uri,
)
from kubeflow_mcp.hub.types import serialize_model_version, serialize_registered_model

logger = logging.getLogger(__name__)

ALLOWED_PROPERTY_TYPES = (str, int, float, bool)


def _build_storage_config(
    storage_key: str | None,
    storage_path: str | None,
    service_account_name: str | None,
) -> Any:
    """Build the SDK StorageConfig, or None when no storage fields were given.

    These are the *names* of a Kubernetes Secret, a bucket sub-path and a
    ServiceAccount. They are not credentials, which is why the tool can accept
    them at all.
    """
    if not any((storage_key, storage_path, service_account_name)):
        return None
    from kubeflow.hub import StorageConfig

    return StorageConfig(
        storage_key=storage_key,
        storage_path=storage_path,
        service_account_name=service_account_name,
    )


def _validate_metadata(metadata: dict[str, Any] | None) -> ToolError | None:
    if metadata is None:
        return None
    if not isinstance(metadata, dict):
        return ToolError(
            error="metadata must be an object",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    if MCP_MANAGED_LABEL in metadata:
        # Reserved here too, otherwise caller metadata merges over the
        # authoritative version marker and ownership becomes forgeable.
        return ToolError(
            error=f"metadata key '{MCP_MANAGED_LABEL}' is reserved",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    for key, value in metadata.items():
        if not isinstance(key, str) or not key:
            return ToolError(
                error="metadata keys must be non-empty strings",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
        if not isinstance(value, ALLOWED_PROPERTY_TYPES):
            return ToolError(
                error=f"metadata value for '{key}' must be a string, number or boolean",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
    return None


def _validate_inputs(
    name: str, version: str, uri: str, metadata: dict[str, Any] | None
) -> ToolError | None:
    return (
        validate_name(name, "name")
        or validate_name(version, "version")
        or validate_uri(uri)
        or _validate_metadata(metadata)
    )


def _check_can_add_version(name: str, version: str) -> ToolError | None:
    """Ownership and duplicate checks for adding a version to an existing model."""
    # Adding a version mutates an existing registered model, so the
    # ownership convention applies to it.
    if get_effective_persona() != "platform-admin":
        ownership = mcp_utils.get_hub_model_ownership(name)
        if ownership is None:
            return ToolError(
                error=f"Cannot verify ownership of registered model '{name}'",
                error_code=ErrorCode.SDK_ERROR,
                details={"hint": "Retry, or use platform-admin persona to bypass."},
            )
        if ownership == mcp_utils.HUB_OWNERSHIP_UNMANAGED:
            return ToolError(
                error=f"Registered model '{name}' was not created by MCP",
                error_code=ErrorCode.VALIDATION_ERROR,
                details={
                    "hint": (
                        "Non-admin personas can only add versions to models created "
                        "through MCP tools. Use platform-admin persona for others."
                    )
                },
            )

    # The SDK raises on a duplicate version. Reporting it at preview
    # time is clearer than letting the confirmed call fail.
    try:
        duplicate = call_with_auth_retry(lambda c: c.get_model_version(name, version))
    except Exception:
        duplicate = None
    if duplicate is not None:
        return ToolError(
            error=f"Version '{version}' already exists on model '{name}'",
            error_code=ErrorCode.VALIDATION_ERROR,
            details={"hint": "Choose a different version string."},
        )
    return None


def _read_back(name: str, version: str) -> tuple[dict[str, bool | None], str | None]:
    """Report what the registry holds after ``register_model`` failed.

    The SDK raises without saying how far it got, so this reads the registry
    back. The ``*_exists`` flags are observed state and do not say who created
    the object. ``None`` means the flag could not be read, and the second return
    value is then the reason.
    """
    state: dict[str, bool | None] = {
        "model_exists": None,
        "version_exists": None,
        "artifact_exists": None,
        "marker_written": False,
    }
    reads: list[tuple[str, Callable[[Any], Any]]] = [
        ("model_exists", lambda c: c.get_model(name)),
        ("version_exists", lambda c: c.get_model_version(name, version)),
        ("artifact_exists", lambda c: c.get_model_artifact(name, version)),
    ]
    exists = True
    for flag, read in reads:
        # Once a parent is missing there is nothing below it to look up.
        if exists:
            try:
                exists = call_with_auth_retry(read) is not None
            except ValueError:
                exists = False
            except Exception as e:
                logger.warning("could not read back registration state: %s", e)
                return state, f"{type(e).__name__}: {e}"
        state[flag] = exists
    return state, None


def _recovery_hint(state: dict[str, bool | None], duplicate: bool) -> str | None:
    """Say what the caller can safely do next after a failed registration."""
    hints = []
    if duplicate:
        hints.append(
            "The version already existed, so this call created neither the version "
            "nor its artifact."
        )
    if None in state.values():
        hints.append(
            "The registry could not be read back, so null flags are unknown. "
            "Check with get_model_version before retrying."
        )
    elif state["artifact_exists"]:
        hints.append(
            "The version may come from another caller. Compare the stored uri from "
            "get_model_version with yours before relying on it."
        )
    elif state["version_exists"]:
        hints.append(
            "The version has no artifact and cannot be registered again. "
            "Use a different version string."
        )
    return " ".join(hints) or None


def register_model(
    name: str,
    uri: str,
    version: str,
    model_format_name: str | None = None,
    model_format_version: str | None = None,
    version_description: str | None = None,
    metadata: dict[str, Any] | None = None,
    storage_key: str | None = None,
    storage_path: str | None = None,
    service_account_name: str | None = None,
    confirmed: bool = False,
) -> dict[str, Any]:
    """Register a model version in the Model Registry.

    The model must already be in remote storage; this records where it lives,
    it does not upload anything. Requires ``confirmed=True`` to execute, and
    the first call returns a preview.

    ``author`` and ``owner`` are not parameters. They come from the server's
    configured ``HubConfig.author``, so an agent cannot attribute a
    registration to someone else.

    Args:
        name: Registered model name. Reused when the model already exists.
        uri: Artifact location. Scheme must be one of s3, gs, oci, hf, pvc, https.
        version: Version string. Must not already exist on the model.
        model_format_name: Format name, for example ``onnx``.
        model_format_version: Format version.
        version_description: Description recorded on the version.
        metadata: Extra custom properties for the version.
        storage_key: Name of the Kubernetes Secret holding storage credentials.
        storage_path: Path within the storage bucket.
        service_account_name: ServiceAccount used to read the artifact.
        confirmed: Set ``True`` to register. ``False`` returns a preview.

    Returns:
        dict: Preview including ``creates_model``, then the registered model
        and version.
    """
    input_err = _validate_inputs(name, version, uri, metadata)
    if input_err:
        return input_err.model_dump()

    try:
        existing = None
        try:
            existing = call_with_auth_retry(lambda c: c.get_model(name))
        except ValueError:
            existing = None

        creates_model = existing is None

        if existing is not None:
            version_err = _check_can_add_version(name, version)
            if version_err:
                return version_err.model_dump()

        if not confirmed:
            config: dict[str, Any] = {
                "model": name,
                "version": version,
                "uri": uri,
                "creates_model": creates_model,
                "model_format_name": model_format_name,
                "model_format_version": model_format_version,
            }
            if existing is not None:
                config["existing_owner"] = getattr(existing, "owner", None)
            return PreviewResponse(
                message=(
                    f"Will register version '{version}' of model '{name}'"
                    + (" and create the model." if creates_model else ".")
                    + " Set confirmed=True to proceed."
                ),
                config=config,
            ).model_dump()

        # The marker goes in metadata so the SDK writes it as part of creating
        # the version. That makes it land atomically with the object it marks,
        # which is why the version marker is the authoritative one.
        version_metadata: dict[str, Any] = dict(metadata or {})
        version_metadata[MCP_MANAGED_LABEL] = MCP_MANAGED_VALUE

        kwargs: dict[str, Any] = {
            "name": name,
            "uri": uri,
            "version": version,
            "metadata": version_metadata,
        }
        optional = {
            "model_format_name": model_format_name,
            "model_format_version": model_format_version,
            "version_description": version_description,
            "storage_config": _build_storage_config(
                storage_key, storage_path, service_account_name
            ),
        }
        kwargs.update({key: value for key, value in optional.items() if value is not None})

        try:
            registered = call_write(lambda c: c.register_model(**kwargs))
        except Exception as e:
            tool_error = map_exception(e, f"register_model({name}, {version})")
            state, read_back_error = _read_back(name, version)
            # The SDK raises this before it writes the version. It has no
            # narrower exception type, so the message is the only signal.
            duplicate = f"Version {version} already exists" in str(e)
            details = {**(tool_error.details or {}), "registry_state": state}
            if read_back_error:
                details["read_back_error"] = read_back_error
            hint = _recovery_hint(state, duplicate)
            if hint:
                details["hint"] = hint
            tool_error.details = details
            return tool_error.model_dump()

        # Best-effort fast path only. Its failure does not affect ownership,
        # because the version marker above already settles it.
        marker_on_model = False
        try:

            def mark(client: Any) -> None:
                props = dict(getattr(registered, "custom_properties", None) or {})
                props[MCP_MANAGED_LABEL] = MCP_MANAGED_VALUE
                registered.custom_properties = props
                client.update_model(registered)

            call_write(mark)
            marker_on_model = True
        except Exception as e:
            logger.warning("model-level marker for %s not written: %s", name, e)

        created_version = None
        try:
            created_version = call_with_auth_retry(lambda c: c.get_model_version(name, version))
        except Exception as e:
            logger.warning("post-register version read for %s/%s failed: %s", name, version, e)

        return ToolResponse(
            data={
                "model": serialize_registered_model(registered),
                "version": (
                    serialize_model_version(created_version)
                    if created_version is not None
                    else {"name": version}
                ),
                "created_model": creates_model,
                "model_marker_written": marker_on_model,
                "message": f"Registered version '{version}' of model '{name}'",
            }
        ).model_dump()

    except Exception as e:
        return map_exception(e, f"register_model({name}, {version})").model_dump()
