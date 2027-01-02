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

"""Lifecycle tools for the Model Registry."""

import logging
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
)
from kubeflow_mcp.hub.types import serialize_model_version, serialize_registered_model

logger = logging.getLogger(__name__)

ALLOWED_PROPERTY_TYPES = (str, int, float, bool)


def _require_mcp_ownership(name: str) -> ToolError | None:
    """Block non-admin personas from mutating models MCP did not create.

    Returns ``None`` when the operation is allowed, otherwise the error to
    return. The three outcomes are kept distinct on purpose: reporting a
    missing model as an ownership problem would blame permissions for what is
    usually a mistyped name, and would answer differently than it does for
    the platform-admin persona.
    """
    if get_effective_persona() == "platform-admin":
        return None

    ownership = mcp_utils.get_hub_model_ownership(name)
    if ownership is None:
        return ToolError(
            error=f"Cannot verify ownership of registered model '{name}'",
            error_code=ErrorCode.SDK_ERROR,
            details={"hint": "Retry, or use platform-admin persona to bypass."},
        )
    if ownership == mcp_utils.HUB_OWNERSHIP_MISSING:
        return ToolError(
            error=f"Registered model '{name}' not found",
            error_code=ErrorCode.RESOURCE_NOT_FOUND,
        )
    if ownership == mcp_utils.HUB_OWNERSHIP_UNMANAGED:
        return ToolError(
            error=f"Registered model '{name}' was not created by MCP",
            error_code=ErrorCode.VALIDATION_ERROR,
            details={
                "hint": (
                    "Non-admin personas can only edit models registered through MCP "
                    "tools. Use platform-admin persona for externally created models."
                )
            },
        )
    return None


def _require_marked_version(target: Any, label: str) -> ToolError | None:
    """Block non-admin personas from editing a version MCP did not register.

    Owning the model is not enough: another registry client can add its own
    versions to a model that MCP created. ``register_model`` marks every version
    it writes, so the version's own marker always settles this.
    """
    if get_effective_persona() == "platform-admin":
        return None
    props = getattr(target, "custom_properties", None) or {}
    if props.get(MCP_MANAGED_LABEL) == MCP_MANAGED_VALUE:
        return None
    return ToolError(
        error=f"{label} was not registered by MCP",
        error_code=ErrorCode.VALIDATION_ERROR,
        details={
            "hint": (
                "Non-admin personas can only edit versions registered through MCP "
                "tools. Use platform-admin persona for externally created versions."
            )
        },
    )


def _get_editable_target(name: str, version: str | None, label: str) -> Any:
    """Read the model or version to edit, or return the ``ToolError`` that blocks it."""
    try:
        if version is not None:
            target = call_with_auth_retry(lambda c: c.get_model_version(name, version))
        else:
            target = call_with_auth_retry(lambda c: c.get_model(name))
    except ValueError:
        target = None

    if target is None:
        return ToolError(error=f"{label} not found", error_code=ErrorCode.RESOURCE_NOT_FOUND)
    if version is not None:
        return _require_marked_version(target, label) or target
    return target


def _validate_changes(
    description: str | None,
    set_properties: dict[str, Any] | None,
    remove_keys: list[str] | None,
) -> ToolError | None:
    if description is None and not set_properties and not remove_keys:
        return ToolError(
            error="No changes requested. Pass description, set_properties or remove_keys.",
            error_code=ErrorCode.VALIDATION_ERROR,
        )

    if set_properties is not None:
        if not isinstance(set_properties, dict):
            return ToolError(
                error="set_properties must be an object",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
        if MCP_MANAGED_LABEL in set_properties:
            return ToolError(
                error=f"property '{MCP_MANAGED_LABEL}' is reserved",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
        for key, value in set_properties.items():
            if not isinstance(key, str) or not key:
                return ToolError(
                    error="set_properties keys must be non-empty strings",
                    error_code=ErrorCode.VALIDATION_ERROR,
                )
            if not isinstance(value, ALLOWED_PROPERTY_TYPES):
                return ToolError(
                    error=f"set_properties value for '{key}' must be a string, number or boolean",
                    error_code=ErrorCode.VALIDATION_ERROR,
                )

    if remove_keys is not None:
        if not isinstance(remove_keys, list):
            return ToolError(
                error="remove_keys must be a list of property names",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
        if MCP_MANAGED_LABEL in remove_keys:
            return ToolError(
                error=f"property '{MCP_MANAGED_LABEL}' is reserved and cannot be removed",
                error_code=ErrorCode.VALIDATION_ERROR,
            )

    if set_properties and remove_keys:
        overlap = sorted(set(set_properties) & set(remove_keys))
        if overlap:
            return ToolError(
                error=f"keys appear in both set_properties and remove_keys: {overlap}",
                error_code=ErrorCode.VALIDATION_ERROR,
            )
    return None


def update_model_metadata(
    name: str,
    version: str | None = None,
    description: str | None = None,
    set_properties: dict[str, Any] | None = None,
    remove_keys: list[str] | None = None,
    expected_last_update_time: int | None = None,
    confirmed: bool = False,
) -> dict[str, Any]:
    """Edit the description and custom properties of a model or version.

    Metadata only. It cannot change a model's artifact, URI or version
    history. Requires ``confirmed=True`` to execute, and the first call
    returns a preview with a before/after diff.

    Pass ``expected_last_update_time`` from the preview to make the write
    conditional: if the object changed in between, the update aborts instead
    of silently overwriting the other writer's change.

    Args:
        name: Registered model name.
        version: Version string. When omitted, the registered model is edited.
        description: New description.
        set_properties: Custom properties to add or overwrite.
        remove_keys: Custom property names to remove.
        expected_last_update_time: Guard against a concurrent update.
        confirmed: Set ``True`` to apply. ``False`` returns a preview.

    Returns:
        dict: Preview with ``before``/``after`` and the current
        ``last_update_time_since_epoch``, then the updated object.
    """
    name_err = validate_name(name, "name")
    if name_err:
        return name_err.model_dump()
    if version is not None:
        version_err = validate_name(version, "version")
        if version_err:
            return version_err.model_dump()

    change_err = _validate_changes(description, set_properties, remove_keys)
    if change_err:
        return change_err.model_dump()

    if version is None:
        owner_err = _require_mcp_ownership(name)
        if owner_err is not None:
            return owner_err.model_dump()

    target_label = f"version '{version}' of model '{name}'" if version else f"model '{name}'"
    # Not str.capitalize(): that would lowercase the model name in the message.
    sentence_label = target_label[0].upper() + target_label[1:]

    try:
        target = _get_editable_target(name, version, sentence_label)
        if isinstance(target, ToolError):
            return target.model_dump()

        current_stamp = getattr(target, "last_update_time_since_epoch", None)
        if expected_last_update_time is not None and str(current_stamp) != str(
            expected_last_update_time
        ):
            return ToolError(
                error=f"{sentence_label} changed since the preview and was not updated",
                error_code=ErrorCode.VALIDATION_ERROR,
                details={
                    "expected_last_update_time": expected_last_update_time,
                    "actual_last_update_time": current_stamp,
                    "hint": "Re-run the preview and confirm again.",
                },
            ).model_dump()

        before_props = dict(getattr(target, "custom_properties", None) or {})
        after_props = dict(before_props)
        for key in remove_keys or []:
            after_props.pop(key, None)
        after_props.update(set_properties or {})

        before = {
            "description": getattr(target, "description", None),
            "custom_properties": before_props,
        }
        after = {
            "description": description if description is not None else before["description"],
            "custom_properties": after_props,
        }

        if not confirmed:
            return PreviewResponse(
                message=f"Will update {target_label}. Set confirmed=True to proceed.",
                config={
                    "model": name,
                    "version": version,
                    "before": before,
                    "after": after,
                    "last_update_time_since_epoch": current_stamp,
                },
            ).model_dump()

        if description is not None:
            target.description = description
        target.custom_properties = after_props

        if version is not None:
            call_write(lambda c: c.update_model_version(target))
            updated = call_with_auth_retry(lambda c: c.get_model_version(name, version))
            payload = serialize_model_version(updated) if updated is not None else after
        else:
            call_write(lambda c: c.update_model(target))
            updated = call_with_auth_retry(lambda c: c.get_model(name))
            payload = serialize_registered_model(updated) if updated is not None else after

        return ToolResponse(
            data={
                "model": name,
                "version": version,
                "updated": payload,
                "message": f"Updated {target_label}",
            }
        ).model_dump()

    except Exception as e:
        return map_exception(e, f"update_model_metadata({name}, {version})").model_dump()
