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
import sys
from dataclasses import asdict, dataclass

__version__ = "1.0.0"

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
APPLE_TIERS: list[tuple[str, float, float, int, float]] = [
    ("M4/M5 Max 64 GB", 64.0, 546.0, 1, 0.75),
    ("M4/M5 Max 128 GB", 128.0, 546.0, 1, 0.75),
    ("M3/M5 Ultra 256 GB", 256.0, 819.0, 1, 0.75),
    ("M5 Ultra 512 GB", 512.0, 819.0, 1, 0.75),
    ("2x M5 Ultra 1024 GB (TB5)", 1024.0, 819.0, 2, 0.72),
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
    if not math.isfinite(params_b) or params_b <= 0:
        raise ValueError("params_b must be a finite number > 0")
    act = active_b if active_b is not None else params_b
    if not math.isfinite(act) or act <= 0 or act > params_b:
        raise ValueError("active_b must satisfy 0 < active_b <= params_b")
    if context_tokens <= 0:
        raise ValueError("context_tokens must be > 0")
    if slots < 1:
        raise ValueError("slots must be >= 1")
    if not math.isfinite(extra_gib) or extra_gib < 0:
        raise ValueError("extra_gib must be >= 0")
    q_key = quant.lower()
    if q_key not in QUANT_BPW:
        raise ValueError(f"Unsupported quant '{quant}'. Choose from: {sorted(QUANT_BPW)}")
    kv_key = kv_quant.lower()
    if kv_key not in KV_BYTES_PER_ELEM:
        raise ValueError(f"Unsupported kv_quant '{kv_quant}'. Choose from: {sorted(KV_BYTES_PER_ELEM)}")

    bpw = QUANT_BPW[q_key]
    weights_bytes = params_b * 1e9 * (bpw / 8.0)
    weights_gib = weights_bytes / (1024**3)

    kv_bytes = layers * kv_heads * head_dim * 2 * KV_BYTES_PER_ELEM[kv_key] * context_tokens * slots
    kv_gib = kv_bytes / (1024**3)
    overhead_gib = 3.5 + extra_gib
    total_gib = weights_gib + kv_gib + overhead_gib

    active_weight_gb = act * 1e9 * (bpw / 8.0) / 1e9
    active_kv_gb = (kv_bytes / slots) / 1e9

    tiers = []
    for name, ram_gb, bw_gbs, nodes, eff in APPLE_TIERS:
        usable_gib = (ram_gb * 0.9313) - (os_reserve_gib_per_node * nodes)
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Apple Silicon Unified Memory & Local LLM Fit Calculator")
    ap.add_argument("--version", action="version", version=f"m5-fit {__version__}")
    ap.add_argument("--params-b", type=float, required=True, help="Total parameters in billions (e.g. 422.2)")
    ap.add_argument("--active-b", type=float, default=None, help="Active MoE parameters in billions (e.g. 24)")
    ap.add_argument("--quant", default="mxfp4", choices=sorted(QUANT_BPW))
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--layers", type=int, default=64)
    ap.add_argument("--kv-heads", type=int, default=8)
    ap.add_argument("--kv-quant", default="fp16", choices=sorted(KV_BYTES_PER_ELEM))
    ap.add_argument("--extra-gib", type=float, default=0.0, help="MTP head + Vision mmproj GiB")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        res = calculate_fit(
            params_b=args.params_b,
            active_b=args.active_b,
            quant=args.quant,
            context_tokens=args.ctx,
            slots=args.slots,
            layers=args.layers,
            kv_heads=args.kv_heads,
            kv_quant=args.kv_quant,
            extra_gib=args.extra_gib,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(asdict(res), indent=2))
    else:
        print(f"m5-fit | {res.params_b}B ({res.active_b}B active) @ {res.quant} | ctx={res.context_tokens} x {res.slots}")
        print(f"Weights: {res.weights_gib} GiB | KV Cache: {res.kv_cache_gib} GiB | Overhead: {res.runtime_overhead_gib} GiB | TOTAL: {res.total_gib} GiB")
        for t in res.tiers:
            mark = "FIT " if t["fits"] else "NO  "
            print(f"  [{mark}] {t['tier']:26s} | headroom={t['headroom_gib']:+7.1f} GiB | ceiling={t['est_decode_ceiling_tok_s']:6.1f} tok/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
