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
from typing import Any

from kubeflow_mcp.common import utils as mcp_utils
from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.types import PreviewResponse, ToolError, ToolResponse
from kubeflow_mcp.common.utils import MCP_MANAGED_LABEL, MCP_MANAGED_VALUE
from kubeflow_mcp.core.policy import get_effective_persona
from kubeflow_mcp.hub.api._common import (
    call_with_auth_retry,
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
    try:
        from model_registry.types import StorageConfig
    except ImportError:  # pragma: no cover - depends on model-registry version
        from model_registry import StorageConfig  # type: ignore[attr-defined,no-redef]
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
    for value, label in ((name, "name"), (version, "version")):
        err = validate_name(value, label)
        if err:
            return err.model_dump()

    uri_err = validate_uri(uri)
    if uri_err:
        return uri_err.model_dump()

    meta_err = _validate_metadata(metadata)
    if meta_err:
        return meta_err.model_dump()

    try:
        existing = None
        try:
            existing = call_with_auth_retry(lambda c: c.get_model(name))
        except ValueError:
            existing = None

        creates_model = existing is None

        if existing is not None:
            # Adding a version mutates an existing registered model, so the
            # ownership convention applies to it.
            if get_effective_persona() != "platform-admin":
                ownership = mcp_utils.get_hub_model_ownership(name)
                if ownership is None:
                    return ToolError(
                        error=f"Cannot verify ownership of registered model '{name}'",
                        error_code=ErrorCode.SDK_ERROR,
                        details={"hint": "Retry, or use platform-admin persona to bypass."},
                    ).model_dump()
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
                    ).model_dump()

            # The SDK raises on a duplicate version. Reporting it at preview
            # time is clearer than letting the confirmed call fail.
            duplicate = None
            try:
                duplicate = call_with_auth_retry(lambda c: c.get_model_version(name, version))
            except ValueError:
                duplicate = None
            except Exception:
                duplicate = None
            if duplicate is not None:
                return ToolError(
                    error=f"Version '{version}' already exists on model '{name}'",
                    error_code=ErrorCode.VALIDATION_ERROR,
                    details={"hint": "Choose a different version string."},
                ).model_dump()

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
        if model_format_name is not None:
            kwargs["model_format_name"] = model_format_name
        if model_format_version is not None:
            kwargs["model_format_version"] = model_format_version
        if version_description is not None:
            kwargs["version_description"] = version_description

        storage_config = _build_storage_config(storage_key, storage_path, service_account_name)
        if storage_config is not None:
            kwargs["storage_config"] = storage_config

        registered = call_with_auth_retry(lambda c: c.register_model(**kwargs))

        # Best-effort fast path only. Its failure does not affect ownership,
        # because the version marker above already settles it.
        marker_on_model = False
        try:

            def mark(client: Any) -> None:
                props = dict(getattr(registered, "custom_properties", None) or {})
                props[MCP_MANAGED_LABEL] = MCP_MANAGED_VALUE
                registered.custom_properties = props
                client.update_model(registered)

            call_with_auth_retry(mark)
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
