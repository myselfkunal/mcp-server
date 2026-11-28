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

"""Hub client module — MCP tools for the Kubeflow Model Registry.

Wraps ``kubeflow.hub.ModelRegistryClient`` (KEP-181) so AI agents can discover,
register and annotate models. Structure mirrors ``trainer/`` and ``spark/``:

├── api/       # Tool implementations (discovery, registration, lifecycle)
├── types/     # SDK-object serialization helpers
└── resources/ # Agent-facing guides

The registry is not a Kubernetes resource, so hub tools take no ``namespace``
parameter. Mutating tools are guarded by the MCP ownership marker instead,
stored as a custom property rather than a label.
"""

from kubeflow_mcp.common.constants import KUBEFLOW_SDK_VERSION_SPEC
from kubeflow_mcp.hub.api.discovery import (
    compare_model_versions,
    get_model_version,
    get_registered_model,
    list_model_versions,
    list_registered_models,
)
from kubeflow_mcp.hub.api.lifecycle import update_model_metadata
from kubeflow_mcp.hub.api.registration import register_model

MODULE_INFO = {
    "name": "hub",
    "description": "Model Registry for artifact versioning",
    "sdk_client": "kubeflow.hub.ModelRegistryClient",
    "sdk_version": KUBEFLOW_SDK_VERSION_SPEC,
    "status": "implemented",
}

TOOLS = [
    list_registered_models,
    get_registered_model,
    list_model_versions,
    get_model_version,
    compare_model_versions,
    register_model,
    update_model_metadata,
]

# ─── Tool metadata (owned by this client module) ───────────────────────────

CLIENT_TOOL_DESCRIPTIONS: dict[str, str] = {
    "list_registered_models": "List registered models in the Model Registry. Bounded by limit.",
    "get_registered_model": "Get one registered model, including its custom properties.",
    "list_model_versions": "List the versions of a registered model. Bounded by limit.",
    "get_model_version": (
        "Get one version of a model, with its artifact URI, format and storage fields."
    ),
    "compare_model_versions": (
        "Compare 2 to 5 versions of one registered model side by side and report "
        "which fields and custom properties differ."
    ),
    "register_model": (
        "Register a model version. The model must already be in remote storage; this "
        "records where it lives. Preview first (confirmed=False), then confirmed=True. "
        "Pass storage Secret/ServiceAccount NAMES, never keys."
    ),
    "update_model_metadata": (
        "Edit the description and custom properties of a model or version. Metadata "
        "only. Preview first (confirmed=False), then confirmed=True."
    ),
}

CLIENT_TOOL_ANNOTATIONS: dict[str, dict] = {
    "list_registered_models": {
        "title": "List Registered Models",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
        "tags": ["discovery", "hub", "models"],
    },
    "get_registered_model": {
        "title": "Get Registered Model",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
        "tags": ["discovery", "hub", "models"],
    },
    "list_model_versions": {
        "title": "List Model Versions",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
        "tags": ["discovery", "hub", "versions"],
    },
    "get_model_version": {
        "title": "Get Model Version",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
        "tags": ["discovery", "hub", "versions", "artifact"],
    },
    "compare_model_versions": {
        "title": "Compare Model Versions",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
        "tags": ["discovery", "hub", "versions", "compare"],
    },
    "register_model": {
        "title": "Register Model Version",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
        "tags": ["hub", "models", "register"],
    },
    "update_model_metadata": {
        # Not destructive: it edits metadata and cannot delete a model, a
        # version or an artifact. Not idempotent, because remove_keys applied
        # twice is not the same as applied once when a key is re-added between.
        "title": "Update Model Metadata",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
        "tags": ["hub", "models", "lifecycle", "metadata"],
    },
}

# ─── Resources (owned by this client module) ───────────────────────────────

CLIENT_RESOURCES: dict[str, tuple[str, str]] = {
    "hub://guides/model-lifecycle": (
        "resources/model-lifecycle.md",
        "Train to register to inspect workflow for the Model Registry.",
    ),
}

# ─── Instruction sections (full tier; compact/minimal auto-derived) ────────
# Hub phases reuse the server's fixed section slots: hub_discovery ->
# "monitoring", hub_registration/hub_lifecycle -> "training".

PHASE_TO_SECTION: dict[str, str | None] = {
    "hub_discovery": "monitoring",
    "hub_registration": "training",
    "hub_lifecycle": "training",
}

INSTRUCTION_SECTIONS: dict[str, dict[str, str]] = {
    "monitoring": {
        "full": """\
MODEL REGISTRY DISCOVERY:
- list_registered_models() -> find registered models
- list_model_versions(name) -> versions of one model
- get_model_version(name, version) -> metadata + artifact URI/format/storage
- compare_model_versions(name, versions=[...]) -> side-by-side diff of 2-5 versions
- Listings are bounded; check truncated and raise limit if needed
- Read hub://guides/model-lifecycle for the train -> register workflow""",
    },
    "training": {
        "full": """\
MODEL REGISTRATION:
- After training completes, register the output with
  register_model(name, uri, version, ...). The model must already be in
  remote storage; pass the storage Secret/ServiceAccount NAMES, never keys
- uri scheme must be one of s3, gs, oci, hf, pvc, https
- ALWAYS preview first (confirmed=False); check creates_model and fix
  duplicate versions before confirming
- update_model_metadata(name, version=None, ...) edits description and
  custom properties only. Preview first, then confirm with
  expected_last_update_time from the preview
- Non-admin personas can only edit models registered through MCP""",
    },
}


__all__ = [
    "MODULE_INFO",
    "TOOLS",
    "CLIENT_TOOL_DESCRIPTIONS",
    "CLIENT_TOOL_ANNOTATIONS",
    "CLIENT_RESOURCES",
    "INSTRUCTION_SECTIONS",
    "PHASE_TO_SECTION",
    *[t.__name__ for t in TOOLS],
]
