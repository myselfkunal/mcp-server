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

"""Tests for the validation the hub tools share."""

import pytest

from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.hub.api._common import validate_uri

SECRET = "hunter2"


@pytest.mark.parametrize(
    "uri",
    [
        "s3://bucket/model",
        "gs://bucket/model",
        "hf://org/model",
        "pvc://claim/model",
        "https://host/model.onnx",
        "oci://registry/model@sha256:abc",
        # What model_registry.utils.s3_uri_from builds.
        "s3://bucket/model?endpoint=http://minio:9000",
        "s3://bucket/model?endpoint=http://minio:9000&defaultRegion=us-east-1",
    ],
)
def test_storage_uris_are_accepted(uri: str) -> None:
    assert validate_uri(uri) is None


@pytest.mark.parametrize(
    "uri",
    [
        f"https://user:{SECRET}@host/model",
        f"s3://key:{SECRET}@bucket/model",
        f"https://host/model?token={SECRET}",
        f"https://host/model?endpoint={SECRET}",
        f"https://host/model#{SECRET}",
        f"s3://bucket/model#{SECRET}",
        f"s3://bucket/model?X-Amz-Signature={SECRET}",
        f"s3://bucket/model?endpoint=http://minio&token={SECRET}",
        f"s3://bucket/model?endpoint=http://user:{SECRET}@minio",
        f"s3://bucket/model?endpoint=http://user:{SECRET}%40minio",
        f"s3://bucket/model?endpoint=http://user:{SECRET}%2540minio",
        f"s3://bucket/model?endpoint=http://minio%3Ftoken={SECRET}",
        f"s3://bucket/model?endpoint=http://minio%253Ftoken={SECRET}",
        f"s3://bucket/model?endpoint=http://minio%23{SECRET}",
        f"s3://bucket/model?endpoint=http://minio%2523{SECRET}",
        f"s3://bucket/model?endpoint=http://minio;token={SECRET}",
        f"s3://bucket/model?endpoint=http://minio?token={SECRET}",
        f"s3://bucket/model?defaultRegion=us:{SECRET}",
        f"https://[{SECRET}/model",
    ],
)
def test_uris_that_can_carry_credentials_are_rejected(uri: str) -> None:
    error = validate_uri(uri)

    assert error is not None
    assert error.error_code == ErrorCode.VALIDATION_ERROR
    assert SECRET not in str(error.model_dump())


def test_s3_uri_from_output_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    utils = pytest.importorskip("model_registry.utils")
    monkeypatch.delenv("AWS_S3_BUCKET", raising=False)

    uri = utils.s3_uri_from("models/m", "bucket", endpoint="http://minio:9000", region="us-east-1")

    assert validate_uri(uri) is None
