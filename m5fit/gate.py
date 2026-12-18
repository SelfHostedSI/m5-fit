"""Compatibility gate F01–F15 evaluation, Zero-PII receipt creation, and A19 verification."""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import time
from pathlib import Path
from typing import Any

from .ed25519 import sign, verify
from .keys import DEFAULT_ISSUER_PUBKEY_HEX
from .probes import SystemFacts, collect_system_facts, detect_target
from .profile import ProfileIntegrityError, ProfileSchemaError, load_and_verify_profile
from .wire import PIILeakError, assert_zero_pii_payload, signing_message

EXIT_GREEN = 0
EXIT_YELLOW = 10
EXIT_RED = 20
EXIT_INVALID_SIGNATURE = 30

TEN_GIB = 10 * 1024**3
MAX_CLOCK_SKEW_S = 300
_NONCE_RE = re.compile(r"^[0-9a-f]{32,128}$")


def evaluate_checks(
    profile: dict[str, Any],
    facts: SystemFacts,
    *,
    offline: bool,
    profile_integrity_ok: bool = True,
) -> tuple[str, int, dict[str, str], dict[str, Any]]:
    """Evaluate all 15 checks F01–F15 deterministically without double-counting Apple Unified Memory."""
    checks: dict[str, str] = {}
    target = profile["target"]
    target_mismatch = facts.target != target

    # F01: Release Integrity
    checks["F01"] = "PASS" if profile_integrity_ok else "RED"

    # F02: Operating System
    supported_builds = set(profile["supported_os_builds"])
    expected_os = "darwin" if target == "apple-native" else "linux"
    if facts.os_name != expected_os or target_mismatch:
        checks["F02"] = "RED"
    elif facts.os_build in supported_builds or facts.os_version in supported_builds:
        checks["F02"] = "PASS"
    elif any(facts.os_version.startswith(b.split(".")[0] + ".") for b in supported_builds if "." in b):
        checks["F02"] = "YELLOW"
    else:
        checks["F02"] = "RED"

    # F03: Architecture
    if facts.is_rosetta:
        checks["F03"] = "RED"
    elif facts.arch in set(profile["supported_arch"]):
        checks["F03"] = "PASS"
    else:
        checks["F03"] = "RED"

    # F04: GPU / Accelerator
    if target == "apple-native":
        checks["F04"] = "PASS" if (facts.os_name == "darwin" and facts.gpu_available) else "RED"
    else:
        checks["F04"] = "PASS" if (facts.os_name == "linux" and facts.gpu_available and facts.nvidia_runtime_ok) else "RED"

    # F05 & F06: RAM & GPU Memory (125% headroom via integer math: 4 * avail >= 5 * req)
    # Apple Silicon Unified Memory is counted ONCE (never sum peak_ram_bytes + peak_gpu_bytes).
    peak_ram = int(profile["peak_ram_bytes"])
    peak_gpu = int(profile["peak_gpu_bytes"])
    if target == "apple-native":
        required_unified = max(peak_ram, peak_gpu)
        unified_ok = (4 * facts.available_ram_bytes) >= (5 * required_unified)
        checks["F05"] = "PASS" if unified_ok else "RED"
        checks["F06"] = "PASS" if unified_ok else "RED"
    else:
        checks["F05"] = "PASS" if (4 * facts.available_ram_bytes) >= (5 * peak_ram) else "RED"
        checks["F06"] = "PASS" if (4 * facts.vram_available_bytes) >= (5 * peak_gpu) else "RED"

    # F07: Disk formula: 2 * installed_bytes + scratch_bytes + 10 GiB
    required_disk = 2 * int(profile["installed_bytes"]) + int(profile["scratch_bytes"]) + TEN_GIB
    checks["F07"] = "PASS" if facts.disk_free_bytes >= required_disk else "RED"

    # F08: Permissions (non-root execution)
    checks["F08"] = "PASS" if not facts.is_root else "RED"

    # F09: Runtime Environment (Apple native python>=3.13 + no Docker; Linux Docker + Compose v2 + NVIDIA)
    if target == "apple-native":
        checks["F09"] = "PASS" if (facts.python_version >= (3, 13, 0) and facts.native_ml_runtime_ok) else "RED"
    else:
        checks["F09"] = "PASS" if (facts.docker_ok and facts.compose_v2_ok and facts.nvidia_runtime_ok) else "RED"

    # F10: Proxy / Offline package mode
    if offline:
        checks["F10"] = "PASS" if facts.offline_bundle_present else "YELLOW"
    else:
        checks["F10"] = "PASS"

    # F11: Document Input Read-Only
    checks["F11"] = "PASS" if facts.input_readonly_ok else "RED"

    # F12: Output Storage Separate & Writable
    checks["F12"] = "PASS" if facts.output_writable_ok else "RED"

    # F13: Deterministic Fixture Test
    checks["F13"] = "PASS" if facts.fixture_ok else "RED"

    # F14: Network Isolation
    checks["F14"] = "PASS" if facts.network_isolation_ok else "RED"

    # F15: Rollback Readiness
    checks["F15"] = "PASS" if facts.rollback_ready else "RED"

    if any(v == "RED" for v in checks.values()) or not profile_integrity_ok or target_mismatch:
        status = "RED"
        exit_code = EXIT_RED
    elif any(v == "YELLOW" for v in checks.values()):
        status = "YELLOW"
        exit_code = EXIT_YELLOW
    else:
        status = "GREEN"
        exit_code = EXIT_GREEN

    metrics = {
        "unified_memory_single_counted": target == "apple-native",
        "required_memory_bytes": max(peak_ram, peak_gpu) if target == "apple-native" else peak_ram,
        "available_ram_bytes": facts.available_ram_bytes,
        "required_disk_bytes": required_disk,
        "disk_free_bytes": facts.disk_free_bytes,
    }
    return status, exit_code, checks, metrics


def build_receipt(
    *,
    target: str,
    release_id: str,
    profile_digest_hex: str,
    tool_digest_hex: str,
    status: str,
    checks: dict[str, str],
    challenge_nonce: str | None = None,
    issued_utc: int | None = None,
    ttl_seconds: int = 259200,
    issuer_privkey_hex: str | None = None,
) -> dict[str, Any]:
    now = int(time.time()) if issued_utc is None else int(issued_utc)
    if challenge_nonce is not None:
        if not isinstance(challenge_nonce, str) or not _NONCE_RE.match(challenge_nonce):
            raise ValueError("INVALID_CHALLENGE_NONCE")
        nonce = challenge_nonce
    else:
        nonce = secrets.token_hex(32)
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "receipt_id": f"rcpt-{secrets.token_hex(12)}",
        "target": target,
        "release_id": release_id,
        "profile_digest": profile_digest_hex,
        "tool_digest": tool_digest_hex,
        "status": status,
        "checks": dict(sorted(checks.items())),
        "challenge_nonce": nonce,
        "issued_utc": now,
        "expires_utc": now + ttl_seconds,
        "trust_level": "ISSUER_SIGNED" if issuer_privkey_hex else "LOCAL_REPORT",
    }
    if issuer_privkey_hex:
        sig = sign(bytes.fromhex(issuer_privkey_hex), signing_message(receipt))
        receipt["signature_ed25519"] = sig.hex()
    else:
        receipt["signature_ed25519"] = None
    assert_zero_pii_payload(receipt)
    return receipt


def verify_receipt_for_purchase(
    receipt: dict[str, Any],
    *,
    pubkey_hex: str = DEFAULT_ISSUER_PUBKEY_HEX,
    now_utc: int | None = None,
    expected_challenge: str | None = None,
    expected_release_id: str | None = None,
    expected_target: str | None = None,
    expected_profile_digest: str | None = None,
) -> tuple[bool, int, str]:
    """Verify compatibility receipt strictly before checkout (A19).

    Returns (purchase_allowed, exit_code, reason).
    """
    try:
        assert_zero_pii_payload(receipt)
    except (PIILeakError, ValueError) as exc:
        return False, EXIT_INVALID_SIGNATURE, f"PII_IN_RECEIPT:{exc}"

    sig_hex = receipt.get("signature_ed25519")
    if not isinstance(sig_hex, str) or len(sig_hex) != 128:
        return False, EXIT_INVALID_SIGNATURE, "INVALID_SIGNATURE"

    try:
        pub = bytes.fromhex(pubkey_hex)
        sig = bytes.fromhex(sig_hex)
    except ValueError:
        return False, EXIT_INVALID_SIGNATURE, "INVALID_SIGNATURE"

    if not verify(pub, signing_message(receipt), sig):
        return False, EXIT_INVALID_SIGNATURE, "INVALID_SIGNATURE"

    if receipt.get("schema_version") != 1 or receipt.get("trust_level") != "ISSUER_SIGNED":
        return False, EXIT_INVALID_SIGNATURE, "UNTRUSTED_RECEIPT_LEVEL"

    if expected_challenge is not None and receipt.get("challenge_nonce") != expected_challenge:
        return False, EXIT_INVALID_SIGNATURE, "CHALLENGE_MISMATCH"

    if expected_release_id is not None and receipt.get("release_id") != expected_release_id:
        return False, EXIT_RED, "RELEASE_MISMATCH"

    if expected_target is not None and receipt.get("target") != expected_target:
        return False, EXIT_RED, "TARGET_MISMATCH"

    if expected_profile_digest is not None and receipt.get("profile_digest") != expected_profile_digest:
        return False, EXIT_RED, "PROFILE_DIGEST_MISMATCH"

    now = int(time.time()) if now_utc is None else int(now_utc)
    issued = receipt.get("issued_utc")
    expires = receipt.get("expires_utc")
    if isinstance(issued, bool) or not isinstance(issued, int) or isinstance(expires, bool) or not isinstance(expires, int):
        return False, EXIT_RED, "INVALID_TIMESTAMPS"
    if now > expires or expires < issued or issued > now + MAX_CLOCK_SKEW_S:
        return False, EXIT_RED, "RECEIPT_EXPIRED"

    checks = receipt.get("checks")
    expected_keys = {f"F{i:02d}" for i in range(1, 16)}
    if not isinstance(checks, dict) or set(checks.keys()) != expected_keys:
        return False, EXIT_RED, "INCOMPLETE_CHECKS"

    if receipt.get("status") != "GREEN" or any(v != "PASS" for v in checks.values()):
        return False, EXIT_RED, "NOT_GREEN"

    return True, EXIT_GREEN, "PURCHASE_ALLOWED"


def run_check_mode(
    *,
    target: str | None,
    offline: bool,
    profile_path: Path,
    tool_path: Path,
    pubkey_hex: str = DEFAULT_ISSUER_PUBKEY_HEX,
    receipt_out: Path | None = None,
    challenge_nonce: str | None = None,
    issuer_privkey_hex: str | None = None,
    input_dir: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    resolved_target = target or detect_target()
    if resolved_target not in {"apple-native", "linux-nvidia"}:
        return EXIT_RED, {
            "schema_version": 1,
            "ok": False,
            "status": "RED",
            "error": "UNSUPPORTED_TARGET",
            "target": "unknown",
        }
    try:
        profile, prof_digest = load_and_verify_profile(profile_path, pubkey_hex=pubkey_hex)
    except ProfileIntegrityError:
        return EXIT_INVALID_SIGNATURE, {
            "schema_version": 1,
            "ok": False,
            "status": "INVALID_SIGNATURE",
            "error": "INVALID_PROFILE_SIGNATURE",
            "target": resolved_target,
        }
    except (ProfileSchemaError, PIILeakError):
        return EXIT_RED, {
            "schema_version": 1,
            "ok": False,
            "status": "RED",
            "error": "INVALID_PROFILE_SCHEMA",
            "target": resolved_target,
        }

    disk_probe_path = output_dir if output_dir is not None else Path.cwd()
    facts = collect_system_facts(
        target=resolved_target,
        disk_path=disk_probe_path,
        offline=offline,
        input_dir=input_dir,
        output_dir=output_dir,
    )
    status, exit_code, checks, metrics = evaluate_checks(profile, facts, offline=offline)
    tool_digest = hashlib.sha256(tool_path.read_bytes()).hexdigest()

    receipt = build_receipt(
        target=resolved_target,
        release_id=profile["release_id"],
        profile_digest_hex=prof_digest,
        tool_digest_hex=tool_digest,
        status=status,
        checks=checks,
        challenge_nonce=challenge_nonce,
        issuer_privkey_hex=issuer_privkey_hex,
    )

    if receipt_out is not None:
        import os

        receipt_out.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(receipt_out, flags, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
            fh.flush()

    report = {
        "schema_version": 1,
        "ok": exit_code == EXIT_GREEN,
        "status": status,
        "exit_code": exit_code,
        "target": resolved_target,
        "release_id": profile["release_id"],
        "offline": offline,
        "checks": checks,
        "metrics": metrics,
        "receipt": receipt,
    }
    assert_zero_pii_payload(report)
    return exit_code, report
