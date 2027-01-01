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

"""Tests for the registration tool's SDK argument building."""

import pytest

pytest.importorskip("model_registry")

from kubeflow.hub import StorageConfig

from kubeflow_mcp.hub.api.registration import _build_storage_config


def test_storage_names_become_an_sdk_storage_config() -> None:
    config = _build_storage_config("my-secret", "models/m", "my-sa")

    assert isinstance(config, StorageConfig)
    assert config.storage_key == "my-secret"
    assert config.storage_path == "models/m"
    assert config.service_account_name == "my-sa"


def test_no_storage_names_means_no_storage_config() -> None:
    assert _build_storage_config(None, None, None) is None
