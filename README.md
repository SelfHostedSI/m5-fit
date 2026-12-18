# m5-fit

Zero-dependency Python 3.13 CLI to calculate unified-memory footprint, FP16/Q8/Q4 KV-cache sizing, and memory-bandwidth decode ceilings for open-weight LLMs (7B to 1T+) across 64 GB to 1,024 GB Apple Silicon Macs.

- **Interactive web companion:** [Apple Silicon Memory & Roofline Calculator](https://www.stevenkramp.de/lab/m5-memory-calculator/)
- **Bare-metal calibration data:** [Mistral 5 Flash 422B (MXFP4) on 512 GB M5 Ultra](https://www.stevenkramp.de/lab/mistral-5-flash-422b-m5-ultra/)

## Quick Start

```bash
# Mistral 5 Flash 422B (MXFP4 + 12.5 GB MTP + 3.4 GB Pixtral Vision) at 32K context
python3 m5_fit.py --params-b 422.2 --active-b 24 --quant mxfp4 --ctx 32768 --extra-gib 15.8

# Machine-readable JSON output for CI or sizing scripts
python3 m5_fit.py --params-b 35 --active-b 3 --quant oq6 --ctx 65536 --slots 4 --json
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
