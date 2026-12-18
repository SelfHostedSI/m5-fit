"""Release profile loading and strict schema/signature validation."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .ed25519 import verify
from .keys import DEFAULT_ISSUER_PUBKEY_HEX
from .wire import assert_zero_pii_payload, canonical_json_bytes, signing_message

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
RELEASE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
ALLOWED_TARGETS = {"apple-native", "linux-nvidia"}


class ProfileIntegrityError(ValueError):
    """Raised when profile signature is invalid or tampered."""


class ProfileSchemaError(ValueError):
    """Raised when profile contains invalid or placeholder fields."""


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def profile_digest(profile: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(profile)).hexdigest()


def load_and_verify_profile(
    profile_path: Path,
    *,
    pubkey_hex: str = DEFAULT_ISSUER_PUBKEY_HEX,
) -> tuple[dict[str, Any], str]:
    """Load profile JSON, verify Ed25519 signature, and reject placeholder/zero values."""
    try:
        data = json.loads(profile_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ProfileSchemaError(f"UNREADABLE_PROFILE:{type(exc).__name__}") from exc
    if not isinstance(data, dict):
        raise ProfileSchemaError("PROFILE_NOT_OBJECT")

    assert_zero_pii_payload(data)

    sig_hex = data.get("signature_ed25519") or data.get("signature")
    if not isinstance(sig_hex, str) or len(sig_hex) != 128:
        raise ProfileIntegrityError("MISSING_OR_MALFORMED_SIGNATURE")
    try:
        pub = bytes.fromhex(pubkey_hex)
        sig = bytes.fromhex(sig_hex)
    except ValueError as exc:
        raise ProfileIntegrityError("INVALID_HEX_KEY_OR_SIG") from exc

    if not verify(pub, signing_message(data), sig):
        raise ProfileIntegrityError("INVALID_PROFILE_SIGNATURE")

    if data.get("profile_version") != 1:
        raise ProfileSchemaError("UNSUPPORTED_PROFILE_VERSION")
    if data.get("target") not in ALLOWED_TARGETS:
        raise ProfileSchemaError("UNSUPPORTED_PROFILE_TARGET")
    release_id = data.get("release_id")
    if not isinstance(release_id, str) or not RELEASE_ID_RE.match(release_id):
        raise ProfileSchemaError("INVALID_RELEASE_ID")

    os_builds = data.get("supported_os_builds")
    if not isinstance(os_builds, list) or not os_builds or not all(isinstance(x, str) and x.strip() for x in os_builds):
        raise ProfileSchemaError("EMPTY_SUPPORTED_OS_BUILDS")

    arches = data.get("supported_arch")
    if not isinstance(arches, list) or not arches or not all(isinstance(x, str) and x.strip() for x in arches):
        raise ProfileSchemaError("EMPTY_SUPPORTED_ARCH")

    for digest_key in ("runtime_digest", "model_digest", "fixture_digest"):
        val = data.get(digest_key)
        if not isinstance(val, str) or not HEX64_RE.match(val):
            raise ProfileSchemaError(f"INVALID_DIGEST_OR_PLACEHOLDER:{digest_key}")

    for pos_key in ("peak_ram_bytes", "installed_bytes", "scratch_bytes"):
        val = data.get(pos_key)
        if not _is_int(val) or val <= 0:
            raise ProfileSchemaError(f"INVALID_POSITIVE_INT:{pos_key}")

    gpu_val = data.get("peak_gpu_bytes")
    if not _is_int(gpu_val) or gpu_val < 0:
        raise ProfileSchemaError("INVALID_PEAK_GPU_BYTES")

    return data, profile_digest(data)
