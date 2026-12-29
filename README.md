# m5-fit

m5-fit estimates whether an open-weight LLM fits into the unified memory of an Apple Silicon Mac, and how fast it can decode there. It runs offline with the Python standard library.

![Unified memory capacity for local LLMs, 2x 512 GB M5 Ultra](./docs/obsidian-unified-memory-capacity.png)

| Setup | Consumer GPU | M5 Ultra |
|---|---:|---:|
| Dual M5 Ultra vs RTX 5090 | 32 GB | 1,024 GB |
| Single M5 Ultra vs RTX 4090 | 24 GB | 512 GB |

Hardware comparison of usable memory, 2x 512 GB M5 Ultra. Capacity decides which models run locally.

Zero-dependency Python 3.13 CLI to calculate unified-memory footprint, FP16/Q8/Q4 KV-cache sizing, and memory-bandwidth decode ceilings for open-weight LLMs (7B to 1T+) across 64 GB to 1,024 GB Apple Silicon Macs, plus an F01-F15 RFC 8032 Ed25519 pre-flight compatibility gate (`--check`).

## Estimate a four-slot workload offline

Run from the repository root with Python 3.13. No model or hardware probe is needed.

```bash
python3.13 m5_fit.py --params-b 35 --active-b 3 --quant oq6 --ctx 65536 --slots 4 --json
```

The default geometry gives a 64 GiB KV cache and 93.98 GiB in total. The 64 GB tier reports `fits: false`.
These are estimates. Check the actual layer count and KV heads for your model. For a negative control,
add `--layers 0`. The calculator should exit with code 2 and emit no fit report.

![m5-fit Obsidian & Sapphire Overview](./docs/preview.png)

> **Want this on your own data?** Free hardware check: https://www.stevenkramp.de/check/?src=gh

- **Interactive web companion:** [Apple Silicon Memory & Roofline Calculator](https://www.stevenkramp.de/lab/m5-memory-calculator/)
- **Bare-metal calibration data:** [Mistral 5 Flash 422B (MXFP4) on 512 GB M5 Ultra](https://www.stevenkramp.de/lab/mistral-5-flash-422b-m5-ultra/)
- **YouTube walkthrough (4:51):** [Apple M5 Ultra 512GB Local LLM Test: 422B Model, 0 Swap, 35 tok/s](https://youtu.be/58EFBd-KIh4)

## Benchmark Walkthrough (YouTube)

[![Watch on YouTube: Apple M5 Ultra 512GB Local LLM Test: 422B Model, 0 Swap, 35 tok/s](https://i.ytimg.com/vi/58EFBd-KIh4/maxresdefault.jpg)](https://youtu.be/58EFBd-KIh4)

*Watch the 4:51 bare-metal walkthrough on [@SelfHostedSI](https://www.youtube.com/@SelfHostedSI): `244.2 GiB` RSS, `0 MiB` swap, `19.18 -> 35.46 tok/s` (`1.85×`) with MTP, `16/16` bit-identical runs, and `481 ms` Pixtral image encode.*

## Quick Start

```bash
# Mistral 5 Flash 422B (MXFP4 + 12.5 GB MTP + 3.4 GB Pixtral Vision) at 32K context
python3 m5_fit.py --params-b 422.2 --active-b 24 --quant mxfp4 --ctx 32768 --extra-gib 15.8

# Run F01-F15 hardware & runtime compatibility pre-flight gate (Zero-PII receipt)
python3 m5_fit.py --check --json
```

## Calibration Reference (Dual 512 GB Mac Studio M5 Ultra)

| Model | Measured Bare-Metal Footprint | Notes |
|---|---:|---|
| Mistral 5 Flash 422B (MXFP4 + MTP + Pixtral) | `244.2 GiB` RSS (64K slot) | `llama.cpp` PR #35028, 0 MiB swap |
| Inkling 2 Small (oQ6 + MTP) | `339.4 GiB` RSS | `oMLX` native M5-NAX |
| DeepSeek-V4.1-Flash (oMLX + MTP) | `475.2 GiB` RSS | `oMLX` native M5-NAX |
| Qwen4-35B-A3B (oQ6e + MTP) | `48.72 GB` weights | Apache-2.0 |

## Run Tests

```bash
python3 -B -W error -m unittest discover -s tests -v
```

- **Dependencies:** None (Python 3.13 stdlib only)
- **License:** MIT

## Follow the measurements

- Daily measurements on X: [@SelfHostedSI](https://x.com/SelfHostedSI)
- Local AI audits and written consulting: [stevenkramp.de/lokale-ki](https://www.stevenkramp.de/lokale-ki/)
