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

"""Tests for the version comparison tool."""

from types import SimpleNamespace
from typing import Any

import pytest

from kubeflow_mcp.common import utils as mcp_utils
from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.hub.api.discovery import compare_model_versions


class FakeClient:
    def get_model_version(self, name: str, version: str) -> Any:
        if version == "missing":
            raise ValueError("not found")
        accuracy = 0.9 if version == "v2" else 0.8
        return SimpleNamespace(
            id=version,
            name=version,
            author="me",
            description="same",
            state="LIVE",
            custom_properties={"accuracy": accuracy, "team": "a"},
        )

    def get_model_artifact(self, name: str, version: str) -> Any:
        if version == "no-artifact":
            raise ValueError("no artifact")
        return SimpleNamespace(
            id="a",
            name=name,
            uri=f"s3://bucket/{version}",
            model_format_name="onnx",
            model_format_version="1",
        )


@pytest.fixture(autouse=True)
def _client(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(mcp_utils, "_build_hub_client", FakeClient)
    mcp_utils.reset_hub_client()
    yield
    mcp_utils.reset_hub_client()


def test_reports_only_what_differs() -> None:
    data = compare_model_versions("m", ["v1", "v2"])["data"]

    assert data["differences"] == {
        "artifact.uri": {"v1": "s3://bucket/v1", "v2": "s3://bucket/v2"},
        "custom_properties.accuracy": {"v1": 0.8, "v2": 0.9},
    }
    assert data["identical"] is False


def test_a_version_without_an_artifact_is_still_compared() -> None:
    data = compare_model_versions("m", ["v1", "no-artifact"])["data"]

    assert data["differences"]["artifact.uri"] == {"v1": "s3://bucket/v1", "no-artifact": None}


def test_a_missing_version_fails_the_comparison() -> None:
    result = compare_model_versions("m", ["v1", "missing"])

    assert result["error_code"] == ErrorCode.RESOURCE_NOT_FOUND


@pytest.mark.parametrize(
    "versions", [["v1"], ["v1", "v1"], ["v1", ""], [f"v{i}" for i in range(6)], "v1"]
)
def test_invalid_version_lists_are_rejected(versions: Any) -> None:
    assert compare_model_versions("m", versions)["error_code"] == ErrorCode.VALIDATION_ERROR
