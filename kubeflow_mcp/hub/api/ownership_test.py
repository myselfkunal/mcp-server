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

"""Tests for how the hub tools decide whether MCP owns a registered model."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from kubeflow_mcp.common import utils as mcp_utils
from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.utils import (
    HUB_OWNERSHIP_MANAGED,
    HUB_OWNERSHIP_UNMANAGED,
    HUB_VERSION_SCAN_LIMIT,
    MCP_MANAGED_LABEL,
    MCP_MANAGED_VALUE,
    get_hub_model_ownership,
)
from kubeflow_mcp.core.policy import get_effective_persona, set_effective_persona
from kubeflow_mcp.hub.api.lifecycle import update_model_metadata

MARKED = {MCP_MANAGED_LABEL: MCP_MANAGED_VALUE}


@pytest.fixture
def versions(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Properties of each version of the one model in the registry."""
    found: list[dict[str, str]] = []
    client = SimpleNamespace(
        get_model=lambda name: SimpleNamespace(name=name, owner="them", custom_properties={}),
        list_model_versions=lambda name: (SimpleNamespace(custom_properties=p) for p in found),
    )
    monkeypatch.setattr(mcp_utils, "_build_hub_client", lambda: client)
    mcp_utils.reset_hub_client()
    yield found
    mcp_utils.reset_hub_client()


def test_marker_on_the_last_scanned_version_counts(versions: list[dict[str, str]]) -> None:
    versions.extend([{}] * (HUB_VERSION_SCAN_LIMIT - 1) + [MARKED])
    assert get_hub_model_ownership("m") == HUB_OWNERSHIP_MANAGED


def test_a_complete_scan_without_a_marker_is_unmanaged(versions: list[dict[str, str]]) -> None:
    versions.extend([{}] * HUB_VERSION_SCAN_LIMIT)
    assert get_hub_model_ownership("m") == HUB_OWNERSHIP_UNMANAGED


def test_a_truncated_scan_is_unknown(versions: list[dict[str, str]]) -> None:
    versions.extend([{}] * HUB_VERSION_SCAN_LIMIT + [MARKED])
    assert get_hub_model_ownership("m") is None


def test_a_matching_empty_model_stays_managed_once_a_version_is_marked(
    versions: list[dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The known limit of the owner check: ``owner`` is not authenticated."""
    monkeypatch.setenv("KUBEFLOW_MCP_HUB_AUTHOR", "them")
    assert get_hub_model_ownership("m") == HUB_OWNERSHIP_MANAGED

    monkeypatch.setenv("KUBEFLOW_MCP_HUB_AUTHOR", "us")
    assert get_hub_model_ownership("m") == HUB_OWNERSHIP_UNMANAGED

    versions.append(MARKED)
    assert get_hub_model_ownership("m") == HUB_OWNERSHIP_MANAGED


def test_unknown_ownership_is_refused_without_blaming_the_model(
    versions: list[dict[str, str]],
) -> None:
    versions.extend([{}] * (HUB_VERSION_SCAN_LIMIT + 1))
    previous = get_effective_persona()
    set_effective_persona("ml-engineer")
    try:
        result = update_model_metadata("m", description="new")
    finally:
        set_effective_persona(previous)

    assert result["error_code"] == ErrorCode.SDK_ERROR
    assert "Cannot verify ownership" in result["error"]
    assert "platform-admin" in result["details"]["hint"]


@pytest.mark.parametrize(
    ("persona", "version_props", "allowed"),
    [
        ("ml-engineer", MARKED, True),
        ("ml-engineer", {}, False),
        ("platform-admin", {}, True),
    ],
)
def test_editing_a_version_needs_the_marker_on_that_version(
    monkeypatch: pytest.MonkeyPatch,
    persona: str,
    version_props: dict[str, str],
    allowed: bool,
) -> None:
    """Another client can add its own version to a model that MCP created."""
    client = MagicMock()
    client.get_model.return_value = SimpleNamespace(
        name="Model-A", owner="us", custom_properties=MARKED
    )
    client.get_model_version.return_value = SimpleNamespace(
        name="V1", description="theirs", custom_properties=version_props
    )
    monkeypatch.setattr(mcp_utils, "_build_hub_client", lambda: client)
    mcp_utils.reset_hub_client()
    previous = get_effective_persona()
    set_effective_persona(persona)
    try:
        result = update_model_metadata("Model-A", version="V1", description="new")
    finally:
        set_effective_persona(previous)
        mcp_utils.reset_hub_client()

    client.update_model_version.assert_not_called()
    if allowed:
        assert result["status"] == "preview"
    else:
        assert result["error_code"] == ErrorCode.VALIDATION_ERROR
        assert result["error"] == "Version 'V1' of model 'Model-A' was not registered by MCP"
