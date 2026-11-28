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

"""Model Registry tool implementations, grouped by phase."""

from kubeflow_mcp.hub.api.discovery import (
    compare_model_versions,
    get_model_version,
    get_registered_model,
    list_model_versions,
    list_registered_models,
)
from kubeflow_mcp.hub.api.lifecycle import update_model_metadata
from kubeflow_mcp.hub.api.registration import register_model

__all__ = [
    "list_registered_models",
    "get_registered_model",
    "list_model_versions",
    "get_model_version",
    "compare_model_versions",
    "register_model",
    "update_model_metadata",
]
