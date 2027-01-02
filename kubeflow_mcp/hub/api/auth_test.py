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

"""How the hub tools behave when the registry rejects the token (401).

Reads recover by rebuilding the client once. Writes are never repeated, because
``register_model`` is three registry writes and a second attempt collides with
what the first one already created.
"""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("mr_openapi")

from model_registry import ModelRegistry
from model_registry.exceptions import StoreError
from model_registry.types import ModelArtifact, ModelVersion, RegisteredModel
from mr_openapi.exceptions import UnauthorizedException

from kubeflow_mcp.common import utils as mcp_utils
from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.utils import MCP_MANAGED_LABEL, MCP_MANAGED_VALUE
from kubeflow_mcp.core.policy import get_effective_persona, set_effective_persona
from kubeflow_mcp.hub.api.lifecycle import update_model_metadata
from kubeflow_mcp.hub.api.registration import register_model

MARKER = {MCP_MANAGED_LABEL: MCP_MANAGED_VALUE}


class FakeRegistry:
    """Registry state shared by every client, plus the token it accepts."""

    def __init__(self) -> None:
        self.model: RegisteredModel | None = None
        self.version: ModelVersion | None = None
        self.artifact: ModelArtifact | None = None
        self.valid_token = 1
        self.expire_before: str | None = None
        self.writes: list[str] = []
        self.clients_built = 0

    def check(self, token: int, step: str) -> None:
        if step == self.expire_before:
            self.expire_before = None
            self.valid_token += 1
        if token != self.valid_token:
            raise UnauthorizedException(status=401, reason="Unauthorized")

    def add_model(self, **properties: Any) -> None:
        self.model = RegisteredModel(id="1", name="m", owner="me", custom_properties=properties)

    def add_version(self, **properties: Any) -> None:
        self.version = ModelVersion(id="2", name="v1", author="me", custom_properties=properties)


class FakeClient:
    """Raises the same exception types as ``ModelRegistryClient``."""

    def __init__(self, registry: FakeRegistry) -> None:
        self._reg = registry
        self._token = registry.valid_token
        registry.clients_built += 1

    def get_model(self, name: str) -> RegisteredModel:
        self._reg.check(self._token, "read")
        if self._reg.model is None:
            raise ValueError(f"Model {name!r} not found")
        return self._reg.model

    def get_model_version(self, name: str, version: str) -> ModelVersion:
        self.get_model(name)
        if self._reg.version is None:
            raise ValueError(f"Model version {version!r} not found")
        return self._reg.version

    def get_model_artifact(self, name: str, version: str) -> ModelArtifact:
        self.get_model_version(name, version)
        if self._reg.artifact is None:
            raise ValueError("Model artifact not found")
        return self._reg.artifact

    def list_model_versions(self, name: str) -> Any:
        self.get_model(name)
        if self._reg.version is not None:
            yield self._reg.version

    def register_model(self, name: str, uri: str, *, version: str, **kwargs: Any) -> Any:
        self._reg.writes.append("register_model")
        self._reg.check(self._token, "model")
        if self._reg.model is None:
            self._reg.add_model()
        self._reg.check(self._token, "version")
        if self._reg.version is not None:
            raise StoreError(f"Version {version} already exists")
        self._reg.add_version(**kwargs["metadata"])
        self._reg.check(self._token, "artifact")
        self._reg.artifact = ModelArtifact(id="3", name=name, uri=uri)
        return self._reg.model

    def update_model(self, model: RegisteredModel) -> RegisteredModel:
        self._reg.writes.append("update_model")
        self._reg.check(self._token, "update")
        return model

    def update_model_version(self, version: ModelVersion) -> ModelVersion:
        self._reg.writes.append("update_model_version")
        self._reg.check(self._token, "update")
        return version


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> Any:
    fake = FakeRegistry()
    monkeypatch.setattr(mcp_utils, "_build_hub_client", lambda: FakeClient(fake))
    mcp_utils.reset_hub_client()
    previous = get_effective_persona()
    set_effective_persona("ml-engineer")
    yield fake
    set_effective_persona(previous)
    mcp_utils.reset_hub_client()


def _register() -> dict[str, Any]:
    return register_model("m", "s3://bucket/m", "v1", confirmed=True)


@pytest.mark.parametrize(
    ("expires_before", "model_exists", "version_exists"),
    [("model", False, False), ("version", True, False), ("artifact", True, True)],
)
def test_register_model_does_not_repeat_the_write(
    registry: FakeRegistry, expires_before: str, model_exists: bool, version_exists: bool
) -> None:
    registry.expire_before = expires_before

    result = _register()

    assert registry.writes == ["register_model"]
    assert result["error_code"] == ErrorCode.PERMISSION_DENIED
    assert "already exists" not in result["error"]
    assert result["details"]["registry_state"] == {
        "model_exists": model_exists,
        "version_exists": version_exists,
        "artifact_exists": False,
        "marker_written": False,
    }


def test_state_includes_a_model_that_was_already_there(registry: FakeRegistry) -> None:
    registry.add_model(**MARKER)
    registry.expire_before = "version"

    state = _register()["details"]["registry_state"]

    assert state["model_exists"] is True
    assert state["version_exists"] is False


def test_version_without_an_artifact_needs_a_new_version_string(registry: FakeRegistry) -> None:
    registry.expire_before = "artifact"

    hint = _register()["details"]["hint"]

    assert "no artifact" in hint
    assert "different version string" in hint


@pytest.mark.parametrize("has_artifact", [True, False])
def test_version_created_by_another_caller_is_not_claimed(
    registry: FakeRegistry, monkeypatch: pytest.MonkeyPatch, has_artifact: bool
) -> None:
    """The other caller gets in after this call's own duplicate check."""
    registry.add_model(**MARKER)
    register = FakeClient.register_model

    def lose_the_race(self: FakeClient, *args: Any, **kwargs: Any) -> Any:
        registry.add_version()
        if has_artifact:
            registry.artifact = ModelArtifact(id="3", name="m", uri="s3://bucket/theirs")
        return register(self, *args, **kwargs)

    monkeypatch.setattr(FakeClient, "register_model", lose_the_race)

    result = _register()

    assert result["error"] == "Version v1 already exists"
    assert result["details"]["registry_state"] == {
        "model_exists": True,
        "version_exists": True,
        "artifact_exists": has_artifact,
        "marker_written": False,
    }
    hint = result["details"]["hint"]
    assert "created neither the version nor its artifact" in hint
    assert ("Compare the stored uri" if has_artifact else "different version string") in hint


def test_sdk_reports_a_duplicate_version_before_writing() -> None:
    """Pins the message that tells a duplicate from a half-finished registration."""

    async def found(*args: Any) -> ModelVersion:
        return ModelVersion(id="2", name="v1", author="them")

    # No upsert on the stub, so a write would raise AttributeError.
    sdk = SimpleNamespace(_api=SimpleNamespace(get_model_version_by_params=found))
    model = RegisteredModel(id="1", name="m", owner="me")

    with pytest.raises(StoreError, match="^Version v1 already exists$"):
        asyncio.run(ModelRegistry._register_new_version(sdk, model, "v1", "me"))


def test_failed_read_back_reports_unknown(
    registry: FakeRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_and_go_down(self: FakeClient, *args: Any, **kwargs: Any) -> None:
        monkeypatch.setattr(FakeClient, "get_model", _raise_down)
        raise StoreError("write failed")

    def _raise_down(self: FakeClient, name: str) -> None:
        raise ConnectionError("registry down")

    monkeypatch.setattr(FakeClient, "register_model", fail_and_go_down)

    result = _register()

    assert result["error"] == "write failed"
    assert result["details"]["registry_state"] == {
        "model_exists": None,
        "version_exists": None,
        "artifact_exists": None,
        "marker_written": False,
    }
    assert result["details"]["read_back_error"] == "ConnectionError: registry down"
    assert "could not be read back" in result["details"]["hint"]


def test_register_model_works_again_after_a_rejected_write(registry: FakeRegistry) -> None:
    registry.expire_before = "model"
    assert _register()["error_code"] == ErrorCode.PERMISSION_DENIED

    assert _register()["success"] is True


def test_expired_token_on_the_model_marker_is_not_fatal(registry: FakeRegistry) -> None:
    registry.expire_before = "update"

    result = _register()

    assert result["success"] is True
    assert result["data"]["model_marker_written"] is False
    assert registry.writes == ["register_model", "update_model"]


@pytest.mark.parametrize(
    ("version", "write"), [(None, "update_model"), ("v1", "update_model_version")]
)
def test_update_does_not_repeat_the_write(
    registry: FakeRegistry, version: str | None, write: str
) -> None:
    registry.add_model(**MARKER)
    registry.add_version(**MARKER)
    registry.expire_before = "update"

    result = update_model_metadata("m", version=version, description="new", confirmed=True)

    assert registry.writes == [write]
    assert result["error_code"] == ErrorCode.PERMISSION_DENIED
    assert registry.clients_built == 1
    assert mcp_utils._hub_client is None


def test_update_recovers_from_a_token_that_expired_before_the_call(registry: FakeRegistry) -> None:
    """The ownership check reads first, so it has to recover too."""
    registry.add_model(**MARKER)
    mcp_utils.get_hub_client()
    registry.expire_before = "read"

    result = update_model_metadata("m", description="new", confirmed=True)

    assert result["success"] is True
    assert registry.writes == ["update_model"]
    assert registry.clients_built == 2


def test_register_recovers_from_a_token_that_expired_before_the_call(
    registry: FakeRegistry,
) -> None:
    mcp_utils.get_hub_client()
    registry.expire_before = "read"

    assert _register()["success"] is True
    assert registry.writes == ["register_model", "update_model"]
