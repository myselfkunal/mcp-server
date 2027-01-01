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

"""Validation, limits and error mapping shared by the hub tools.

These live in one place so the three tool modules cannot drift apart on what
counts as a valid name, how listings are bounded, or which SDK exception maps
to which error code.
"""

import logging
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import parse_qsl, urlparse

from kubeflow_mcp.common import utils as mcp_utils
from kubeflow_mcp.common.constants import ErrorCode
from kubeflow_mcp.common.types import ToolError, exception_details

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 50
MAX_LIMIT = 500
MAX_NAME_LENGTH = 256

# Fixed allowlist of storage schemes a model URI may use. Held as a module
# constant rather than configuration so a deployment cannot widen it by
# accident; adding a scheme is a code change with review. A scheme-present
# check alone would accept file:///etc/..., which points at the registry
# server's own filesystem rather than at model storage.
ALLOWED_URI_SCHEMES = ("s3", "gs", "oci", "hf", "pvc", "https")

# Query strings are where signed URLs carry credentials, so only these two s3
# keys are allowed, and only with values that have no room for a secret.
_S3_QUERY_VALUES = {
    "endpoint": re.compile(r"(https?://)?[\w.:\[\]-]+(/[\w./-]*)?"),
    "defaultRegion": re.compile(r"[A-Za-z0-9-]+"),
}


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def validate_name(value: str, label: str) -> ToolError | None:
    """Validate a model or version name.

    Registry objects are not Kubernetes resources, so ``validate_k8s_name``
    does not apply. Names are checked as bounded, printable, non-empty strings.
    """
    if not isinstance(value, str) or not value.strip():
        return ToolError(
            error=f"{label} must be a non-empty string",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    if len(value) > MAX_NAME_LENGTH:
        return ToolError(
            error=f"{label} exceeds {MAX_NAME_LENGTH} characters",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    if _has_control_chars(value):
        return ToolError(
            error=f"{label} contains control characters",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    return None


def validate_uri(uri: str) -> ToolError | None:
    """Validate a model artifact URI against the scheme allowlist."""
    if not isinstance(uri, str) or not uri.strip():
        return ToolError(
            error="uri must be a non-empty string",
            error_code=ErrorCode.VALIDATION_ERROR,
        )

    try:
        parsed = urlparse(uri)
    except ValueError:
        return ToolError(
            error="uri is not a valid URI",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    if not parsed.scheme:
        return ToolError(
            error="uri must include a scheme",
            error_code=ErrorCode.VALIDATION_ERROR,
            details={"allowed_schemes": list(ALLOWED_URI_SCHEMES)},
        )
    if parsed.scheme.lower() not in ALLOWED_URI_SCHEMES:
        return ToolError(
            error=f"uri scheme '{parsed.scheme}' is not allowed",
            error_code=ErrorCode.VALIDATION_ERROR,
            details={"allowed_schemes": list(ALLOWED_URI_SCHEMES)},
        )
    # Rejected regardless of scheme, so credentials cannot be smuggled
    # through an otherwise allowed one. The error never repeats the URI.
    if "@" in parsed.netloc or "#" in uri or not _is_safe_query(parsed.scheme, parsed.query):
        return ToolError(
            error="uri must not contain credentials, a fragment or a query string",
            error_code=ErrorCode.VALIDATION_ERROR,
            details={
                "hint": (
                    "Pass storage Secret and ServiceAccount names instead. Only s3 URIs "
                    "may have a query string, with the keys endpoint and defaultRegion."
                )
            },
        )
    return None


def _is_safe_query(scheme: str, query: str) -> bool:
    """Allow only the query keys ``model_registry.utils.s3_uri_from`` writes."""
    if not query:
        return True
    if scheme.lower() != "s3":
        return False
    return all(
        key in _S3_QUERY_VALUES and _S3_QUERY_VALUES[key].fullmatch(value)
        for key, value in parse_qsl(query, keep_blank_values=True)
    )


def resolve_limit(limit: int) -> int | ToolError:
    """Clamp and validate a listing limit."""
    if not isinstance(limit, int) or isinstance(limit, bool):
        return ToolError(
            error="limit must be an integer",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    if limit < 1:
        return ToolError(
            error="limit must be at least 1",
            error_code=ErrorCode.VALIDATION_ERROR,
        )
    return min(limit, MAX_LIMIT)


def _is_unauthorized(exc: Exception) -> bool:
    try:
        from mr_openapi.exceptions import UnauthorizedException
    except ImportError:
        return False
    return isinstance(exc, UnauthorizedException)


def _is_forbidden(exc: Exception) -> bool:
    try:
        from mr_openapi.exceptions import ForbiddenException
    except ImportError:
        return False
    return isinstance(exc, ForbiddenException)


def map_exception(exc: Exception, context: str) -> ToolError:
    """Map an SDK exception to a ToolError.

    ``StoreError`` is deliberately **not** treated as not-found: it also covers
    duplicate versions and token problems, so reporting it as RESOURCE_NOT_FOUND
    would mislead the agent into retrying a create that is actually failing for
    another reason. Not-found is resolved through ``ValueError`` at the call
    sites that can distinguish it.
    """
    logger.warning("%s failed: %s", context, exc, exc_info=True)
    if _is_forbidden(exc):
        return ToolError(
            error=f"Permission denied: {exc}",
            error_code=ErrorCode.PERMISSION_DENIED,
            details=exception_details(exc),
        )
    if _is_unauthorized(exc):
        return ToolError(
            error=f"Not authorized against the Model Registry: {exc}",
            error_code=ErrorCode.PERMISSION_DENIED,
            details=exception_details(exc),
        )
    return ToolError(
        error=str(exc),
        error_code=ErrorCode.SDK_ERROR,
        details=exception_details(exc),
    )


def call_with_auth_retry(fn: Callable[[Any], Any]) -> Any:
    """Run a read ``fn(client)``, retrying once on 401 with a freshly built client.

    For reads only. Use ``call_write`` for anything that changes the registry.

    A 401 usually means the cached client is holding a token that has since
    expired. Dropping the client and rebuilding recovers that case. A second
    401 is returned to the caller rather than retried again. 403 is a different
    condition, a valid identity without permission, so it is never retried.
    """
    client = mcp_utils.get_hub_client()
    try:
        return fn(client)
    except Exception as exc:
        if not _is_unauthorized(exc):
            raise
        mcp_utils.reset_hub_client()
        client = mcp_utils.get_hub_client()
        return fn(client)


def call_write(fn: Callable[[Any], Any]) -> Any:
    """Run a write ``fn(client)`` exactly once.

    Mutations are never retried (docs/design/mutation-safety.md).
    ``register_model`` is three registry writes, so repeating it after a 401 on
    the last one fails on the version the first attempt created and hides the
    real cause. The client is still dropped on a 401, so the next call starts
    with a fresh token.
    """
    client = mcp_utils.get_hub_client()
    try:
        return fn(client)
    except Exception as exc:
        if _is_unauthorized(exc):
            mcp_utils.reset_hub_client()
        raise
