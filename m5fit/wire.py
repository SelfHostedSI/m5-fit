"""Canonical JSON serialization, domain separation, and Zero-PII guard for m5-fit."""
from __future__ import annotations

import ipaddress
import json
import re
from typing import Any

DOMAIN_PREFIX = b"PYRAMIDE_M5FIT_V1:"


class PIILeakError(RuntimeError):
    """Raised when forbidden PII, device identifiers, or paths appear in payloads."""


_PII_PATTERNS = (
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
    re.compile(r"\b(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b"),
    re.compile(r"(?:^|/)(?:Users|home|Volumes)/[^/\s]+", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\\\?Users\\\\?[^\\\s]+", re.IGNORECASE),
)

_FORBIDDEN_KEYS = {
    "hostname",
    "host_name",
    "host",
    "username",
    "user",
    "email",
    "ip",
    "ip_address",
    "mac",
    "mac_address",
    "uuid",
    "hardware_uuid",
    "serial_number",
    "home_dir",
    "document_text",
}


def canonical_json_bytes(payload: dict[str, Any], *, exclude_fields: tuple[str, ...] = ("signature_ed25519",)) -> bytes:
    clean = {k: v for k, v in payload.items() if k not in exclude_fields}
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def signing_message(payload: dict[str, Any]) -> bytes:
    return DOMAIN_PREFIX + canonical_json_bytes(payload)


def _extract_ip_candidate(token: str) -> str:
    # Handle [::1]:8080 or 10.0.0.1:8080
    if token.startswith("[") and "]" in token:
        return token[1:token.index("]")]
    if token.count(":") == 1 and "." in token:
        return token.split(":", 1)[0]
    return token


def assert_zero_pii_payload(obj: Any) -> None:
    """Raise PIILeakError if any PII field name, email, IP, MAC, UUID, or user path appears."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() in _FORBIDDEN_KEYS:
                raise PIILeakError(f"FORBIDDEN_PII_KEY:{k}")
            assert_zero_pii_payload(v)
    elif isinstance(obj, list):
        for item in obj:
            assert_zero_pii_payload(item)
    elif isinstance(obj, str):
        for pat in _PII_PATTERNS:
            if pat.search(obj):
                raise PIILeakError("PII_PATTERN_DETECTED")
        for raw_tok in re.split(r"[\s,;]+", obj):
            if not raw_tok:
                continue
            cand = _extract_ip_candidate(raw_tok)
            try:
                ipaddress.ip_address(cand)
            except ValueError:
                continue
            raise PIILeakError("IP_ADDRESS_DETECTED")
