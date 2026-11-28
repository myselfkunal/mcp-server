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

"""Serialization helpers for Model Registry SDK objects.

The SDK returns ``RegisteredModel``/``ModelVersion``/``ModelArtifact`` objects.
Tools must return plain JSON-safe dicts, so every SDK object crosses the
boundary through one of these functions. Keeping them here means the field set
each tool exposes cannot drift between discovery, registration and lifecycle.
"""

from typing import Any

__all__ = [
    "serialize_registered_model",
    "serialize_model_version",
    "serialize_model_artifact",
]


def _state(obj: Any) -> str | None:
    """Return a state as a bare name, not an enum repr.

    ``str(RegisteredModelState.LIVE)`` yields ``"RegisteredModelState.LIVE"``,
    which leaks the Python type into tool output. Agents branch on the value,
    so it has to be the plain name.
    """
    state = getattr(obj, "state", None)
    if state is None:
        return None
    name = getattr(state, "name", None)
    if isinstance(name, str) and name:
        return name
    value = getattr(state, "value", None)
    if isinstance(value, str) and value:
        return value
    return str(state) or None


def _props(obj: Any) -> dict[str, Any]:
    """Return ``custom_properties`` as a plain dict, never ``None``."""
    props = getattr(obj, "custom_properties", None) or {}
    return dict(props)


def serialize_registered_model(model: Any) -> dict[str, Any]:
    """Flatten a ``RegisteredModel`` for tool output."""
    return {
        "name": getattr(model, "name", None),
        "id": getattr(model, "id", None),
        "owner": getattr(model, "owner", None),
        "state": _state(model),
        "description": getattr(model, "description", None),
        "last_update_time_since_epoch": getattr(model, "last_update_time_since_epoch", None),
        "create_time_since_epoch": getattr(model, "create_time_since_epoch", None),
        "custom_properties": _props(model),
    }


def serialize_model_version(version: Any) -> dict[str, Any]:
    """Flatten a ``ModelVersion`` for tool output.

    ``name`` on a ModelVersion is the version string, not the model name.
    """
    return {
        "name": getattr(version, "name", None),
        "id": getattr(version, "id", None),
        "author": getattr(version, "author", None),
        "state": _state(version),
        "description": getattr(version, "description", None),
        "last_update_time_since_epoch": getattr(version, "last_update_time_since_epoch", None),
        "create_time_since_epoch": getattr(version, "create_time_since_epoch", None),
        "custom_properties": _props(version),
    }


def serialize_model_artifact(artifact: Any) -> dict[str, Any]:
    """Flatten a ``ModelArtifact``, including the storage fields.

    ``storage_key`` and ``service_account_name`` are Kubernetes Secret and
    ServiceAccount *names*, not credentials, so they are safe to surface.
    """
    return {
        "uri": getattr(artifact, "uri", None),
        "model_format_name": getattr(artifact, "model_format_name", None),
        "model_format_version": getattr(artifact, "model_format_version", None),
        "storage_key": getattr(artifact, "storage_key", None),
        "storage_path": getattr(artifact, "storage_path", None),
        "service_account_name": getattr(artifact, "service_account_name", None),
    }
