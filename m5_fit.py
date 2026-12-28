#!/usr/bin/env python3.13
"""m5-fit — Apple Silicon Unified Memory & Local LLM Roofline Fit Calculator (MIT License).

Zero external dependencies (Python 3.13 stdlib).
Estimates weight memory, reference FP16/Q8/Q4 GQA KV-cache footprint, concurrency slots, fits-status across
64 / 128 / 256 / 512 / 1024 GB Apple Silicon tiers (with independent per-node macOS RAM reserve),
and memory-bandwidth decode ceiling (tok/s).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

_SELF_DIR = str(Path(__file__).resolve().parent)
if _SELF_DIR not in sys.path:
    sys.path.insert(0, _SELF_DIR)

__version__ = "1.1.0"

QUANT_BPW: dict[str, float] = {
    "fp16": 16.0,
    "bf16": 16.0,
    "q8_0": 8.5,
    "oq6": 6.5,
    "q6_k": 6.56,
    "mxfp4": 4.71,  # Measured native MXFP4 (422.2B -> 248.6 GB incl. scales/norms/embeddings)
    "nvfp4": 4.55,
    "q4_k_m": 4.85,
    "q4_0": 4.5,
}

KV_BYTES_PER_ELEM: dict[str, float] = {
    "fp16": 2.0,
    "q8_0": 1.06,
    "q4_0": 0.56,
}

# (tier name, total nominal GB, aggregate peak bandwidth GB/s, node count, effective decode bw efficiency)
# Dual-Mac TB5 RDMA deducts macOS OS reserve independently per node and accounts for distributed communication overhead.
# Apple lists 1.2 TB/s for the M5 Ultra and 819 GB/s for the M3 Ultra. Mixed tiers use the slower chip.
APPLE_TIERS: list[tuple[str, float, float, int, float]] = [
    ("M4/M5 Max 64 GB", 64.0, 546.0, 1, 0.75),
    ("M4/M5 Max 128 GB", 128.0, 546.0, 1, 0.75),
    ("M3/M5 Ultra 256 GB", 256.0, 819.0, 1, 0.75),
    ("M5 Ultra 512 GB", 512.0, 1200.0, 1, 0.75),
    ("2x M5 Ultra 1024 GB (TB5)", 1024.0, 1200.0, 2, 0.72),
]


@dataclass(frozen=True)
class FitResult:
    params_b: float
    active_b: float
    quant: str
    context_tokens: int
    slots: int
    weights_gib: float
    kv_cache_gib: float
    runtime_overhead_gib: float
    total_gib: float
    tiers: list[dict]


def _finite_number(value: object) -> bool:
    # Exclude booleans. Comparing with the finite endpoints also handles huge Python integers.
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and -sys.float_info.max <= value <= sys.float_info.max)


def calculate_fit(
    *,
    params_b: float,
    active_b: float | None = None,
    quant: str = "mxfp4",
    context_tokens: int = 32768,
    slots: int = 1,
    layers: int = 64,
    kv_heads: int = 8,
    head_dim: int = 128,
    kv_quant: str = "fp16",
    os_reserve_gib_per_node: float = 24.0,
    extra_gib: float = 0.0,
) -> FitResult:
    if not _finite_number(params_b) or params_b <= 0:
        raise ValueError("params_b must be a finite number > 0")
    act = active_b if active_b is not None else params_b
    if not _finite_number(act) or act <= 0 or act > params_b:
        raise ValueError("active_b must satisfy 0 < active_b <= params_b")
    for name, value in (("context_tokens", context_tokens), ("slots", slots),
                        ("layers", layers), ("kv_heads", kv_heads), ("head_dim", head_dim)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (("extra_gib", extra_gib), ("os_reserve_gib_per_node", os_reserve_gib_per_node)):
        if not _finite_number(value) or value < 0:
            raise ValueError(f"{name} must be a finite number >= 0")
    if not isinstance(quant, str) or not isinstance(kv_quant, str):
        raise ValueError("quant and kv_quant must be strings")
    q_key = quant.lower()
    if q_key not in QUANT_BPW:
        raise ValueError(f"Unsupported quant '{quant}'. Choose from: {sorted(QUANT_BPW)}")
    kv_key = kv_quant.lower()
    if kv_key not in KV_BYTES_PER_ELEM:
        raise ValueError(f"Unsupported kv_quant '{kv_quant}'. Choose from: {sorted(KV_BYTES_PER_ELEM)}")

    bpw = QUANT_BPW[q_key]
    weights_bytes = params_b * 1e9 * (bpw / 8.0)
    weights_gib = weights_bytes / (1024**3)

    try:
        kv_bytes = layers * kv_heads * head_dim * 2 * KV_BYTES_PER_ELEM[kv_key] * context_tokens * slots
    except OverflowError as exc:
        raise ValueError("KV-cache dimensions are too large") from exc
    kv_gib = kv_bytes / (1024**3)
    overhead_gib = 3.5 + extra_gib
    total_gib = weights_gib + kv_gib + overhead_gib
    if not math.isfinite(total_gib):
        raise ValueError("Estimated memory must be finite")

    active_weight_gb = act * 1e9 * (bpw / 8.0) / 1e9
    active_kv_gb = (kv_bytes / slots) / 1e9

    tiers = []
    for name, ram_gb, bw_gbs, nodes, eff in APPLE_TIERS:
        usable_gib = (ram_gb * 0.9313) - (os_reserve_gib_per_node * nodes)
        if not math.isfinite(usable_gib - total_gib):
            raise ValueError("Estimated headroom must be finite")
        fits = total_gib <= usable_gib
        headroom = round(usable_gib - total_gib, 1)
        roofline_tps = round((bw_gbs * eff) / max(active_weight_gb + active_kv_gb, 0.1), 1)
        tiers.append({
            "tier": name,
            "nodes": nodes,
            "fits": fits,
            "headroom_gib": headroom,
            "est_decode_ceiling_tok_s": roofline_tps if fits else 0.0,
        })

    return FitResult(
        params_b=params_b,
        active_b=act,
        quant=q_key,
        context_tokens=context_tokens,
        slots=slots,
        weights_gib=round(weights_gib, 2),
        kv_cache_gib=round(kv_gib, 2),
        runtime_overhead_gib=round(overhead_gib, 2),
        total_gib=round(total_gib, 2),
        tiers=tiers,
    )


def _default_profile_path(target: str | None) -> Path:
    from m5fit.probes import detect_target

    resolved = target or detect_target()
    local_path = Path(__file__).resolve().parent / "profiles" / f"{resolved}.json"
    if local_path.is_file():
        return local_path
    return Path(sys.prefix) / "share" / "m5-fit" / "profiles" / f"{resolved}.json"


def _run_check_cli(argv: list[str]) -> int:
    from m5fit.gate import EXIT_INVALID_SIGNATURE, run_check_mode, verify_receipt_for_purchase
    from m5fit.keys import DEFAULT_ISSUER_PUBKEY_HEX

    ap = argparse.ArgumentParser(description="m5-fit Pre-Flight Compatibility Gate (F01–F15)")
    ap.add_argument("--check", action="store_true", help="Run F01–F15 compatibility gate")
    ap.add_argument("--verify-receipt", type=Path, default=None, help="Verify a signed GREEN compatibility receipt")
    ap.add_argument("--target", choices=["apple-native", "linux-nvidia"], default=None)
    ap.add_argument("--offline", action="store_true", help="Verify offline installation bundle readiness")
    ap.add_argument("--json", action="store_true", help="Output structured JSON")
    ap.add_argument("--receipt-out", type=Path, default=None, help="Optional path to write Zero-PII receipt JSON")
    ap.add_argument("--profile", type=Path, default=None, help="Path to signed release profile JSON")
    ap.add_argument("--pubkey-hex", default=None, help="Override Ed25519 issuer public key (hex)")
    ap.add_argument("--challenge-nonce", default=None, help="Optional single-use challenge nonce")
    ap.add_argument("--expected-release-id", default=None, help="Optional expected release_id for receipt verification")
    ap.add_argument("--expected-target", choices=["apple-native", "linux-nvidia"], default=None)
    ap.add_argument("--expected-profile-digest", default=None, help="Optional expected profile SHA-256 hex digest")
    ap.add_argument("--input-dir", type=Path, default=None, help="Optional read-only input directory probe")
    ap.add_argument("--output-dir", type=Path, default=None, help="Optional separate output directory probe")
    args = ap.parse_args(argv)

    pubkey = args.pubkey_hex or os.environ.get("M5_FIT_PUBKEY_HEX") or DEFAULT_ISSUER_PUBKEY_HEX

    if args.verify_receipt is not None:
        try:
            receipt = json.loads(args.verify_receipt.read_text(encoding="utf-8"))
        except Exception as exc:
            out = {"ok": False, "purchase_allowed": False, "exit_code": EXIT_INVALID_SIGNATURE, "reason": f"UNREADABLE_RECEIPT:{type(exc).__name__}"}
            if args.json:
                print(json.dumps(out, indent=2))
            else:
                print(f"INVALID_RECEIPT: {out['reason']}", file=sys.stderr)
            return EXIT_INVALID_SIGNATURE
        allowed, rc, reason = verify_receipt_for_purchase(
            receipt,
            pubkey_hex=pubkey,
            expected_challenge=args.challenge_nonce,
            expected_release_id=args.expected_release_id,
            expected_target=args.expected_target,
            expected_profile_digest=args.expected_profile_digest,
        )
        out = {"ok": allowed, "purchase_allowed": allowed, "exit_code": rc, "reason": reason}
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            print(f"receipt_verify={reason} purchase_allowed={allowed} exit_code={rc}")
        return rc

    profile_path = args.profile if args.profile is not None else _default_profile_path(args.target)
    issuer_priv = os.environ.pop("M5_FIT_ISSUER_PRIVKEY_HEX", None) or None
    try:
        rc, report = run_check_mode(
        target=args.target,
        offline=args.offline,
        profile_path=profile_path,
        tool_path=Path(__file__).resolve(),
        pubkey_hex=pubkey,
        receipt_out=args.receipt_out,
        challenge_nonce=args.challenge_nonce,
        issuer_privkey_hex=issuer_priv,
        input_dir=args.input_dir,
            output_dir=args.output_dir,
        )
    except ValueError as exc:
        err = {"schema_version": 1, "ok": False, "status": "RED", "exit_code": 20, "error": str(exc)}
        if args.json:
            print(json.dumps(err, indent=2))
        else:
            print(f"INVALID_CHECK_INPUT: {exc}", file=sys.stderr)
        return 20
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"m5-fit --check | target={report.get('target')} | status={report.get('status')} | exit={rc}")
        for fid, res in sorted(report.get("checks", {}).items()):
            print(f"  [{res:4s}] {fid}")
    return rc


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--check" in raw_argv or "--verify-receipt" in raw_argv:
        return _run_check_cli(raw_argv)

    ap = argparse.ArgumentParser(description="Apple Silicon Unified Memory & Local LLM Fit Calculator")
    ap.add_argument("--version", action="version", version=f"m5-fit {__version__}")
    ap.add_argument("--params-b", type=float, required=True, help="Total parameters in billions (e.g. 422.2)")
    ap.add_argument("--active-b", type=float, default=None, help="Active MoE parameters in billions (e.g. 24)")
    ap.add_argument("--quant", default="mxfp4", choices=sorted(QUANT_BPW))
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--layers", type=int, default=64)
    ap.add_argument("--kv-heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=128, help="Elements per KV head (default 128)")
    ap.add_argument("--kv-quant", default="fp16", choices=sorted(KV_BYTES_PER_ELEM))
    ap.add_argument("--extra-gib", type=float, default=0.0, help="MTP head + Vision mmproj GiB")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(raw_argv)

    try:
        res = calculate_fit(
            params_b=args.params_b,
            active_b=args.active_b,
            quant=args.quant,
            context_tokens=args.ctx,
            slots=args.slots,
            layers=args.layers,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            kv_quant=args.kv_quant,
            extra_gib=args.extra_gib,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({**asdict(res), "head_dim": args.head_dim}, indent=2))
    else:
        print(f"m5-fit | {res.params_b}B ({res.active_b}B active) @ {res.quant} | ctx={res.context_tokens} x {res.slots} | head_dim={args.head_dim}")
        print(f"Weights: {res.weights_gib} GiB | KV Cache: {res.kv_cache_gib} GiB | Overhead: {res.runtime_overhead_gib} GiB | TOTAL: {res.total_gib} GiB")
        for t in res.tiers:
            mark = "FIT " if t["fits"] else "NO  "
            print(f"  [{mark}] {t['tier']:26s} | headroom={t['headroom_gib']:+7.1f} GiB | ceiling={t['est_decode_ceiling_tok_s']:6.1f} tok/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
