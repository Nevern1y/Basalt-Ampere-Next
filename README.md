<p align="center">
  <img src="assets/ampere-next.png" width="100%" alt="Basalt Ampere Next — local inference on Windows and Linux for Basalt, GGUF and Safetensors">
</p>

<p align="center">
  <strong>Run large language models locally, even when the weights exceed your VRAM.</strong>
</p>

<p align="center">
  <a href="#download"><strong>Download</strong></a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="docs/compatibility.md">Supported models</a> &nbsp; · &nbsp;
  <a href="docs/building.md">Build from source</a>
</p>

<p align="center">
  <a href="https://github.com/Nevern1y/Basalt-Ampere-Next/releases/latest">
    <img src="https://img.shields.io/badge/Windows%20x64-Download-F2662B?style=for-the-badge" alt="Download for Windows x64">
  </a>
  &nbsp;
  <a href="https://github.com/Nevern1y/Basalt-Ampere-Next/releases/latest">
    <img src="https://img.shields.io/badge/Linux%20x64-Download-F2662B?style=for-the-badge" alt="Download for Linux x64">
  </a>
</p>

<p align="center">
  NVIDIA Ampere GPU (SM 86; Ada SM 89 compiled on Windows, untested locally) &nbsp; · &nbsp;
  Windows 10+ or Linux x64 &nbsp; · &nbsp;
  Python 3.12 x64
</p>

## Why Basalt Ampere Next?

**What can you run on the GPU you already own?**

Basalt Ampere Next is an independent fork of [Basalt](https://github.com/jesdga95/basalt). We work inside the inference engine, from the CUDA kernels that multiply quantized weights to the scheduler that decides which parts of a model stay on the GPU. The goal is to make large models practical for local chat and coding agents on everyday PCs.

A mixture-of-experts model uses only some of its experts for each token. We keep frequently used experts in VRAM and move others to system RAM, leaving room for the conversation.

## Supported models & testing status

Basalt Ampere Next builds **10 native CUDA adapters** (`BASALT_MODELS=all`). Any `.gguf` (`llama.cpp`) or `.safetensors` (`Transformers` CPU) model also runs through the shared launcher.

| Model | Adapter | Key capabilities | Status |
| :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** | `qwen4exp` | Swift Q4_K, NVFP4 (v3 sidecar), `experts.layout v8`, DFlash2 / MTP, vision | **Verified locally** |
| **Inkling-2-Mini** | `inkling2` | NVFP4-MX8, dynamic RAM spill, DSpark (`spec=16`), vision, checkpoints | **Verified locally** |
| **Muse Glimmer 1.5 30B** | `museglimmer` | 1M, NVFP4 / MXFP8 / STQ (`PAIR1`), DFlash2, vision, split up to 8 GPUs | Compiled · Needs testing |
| **Qwen3.8-Flash-Next** | `qwen4exp` | 262K+ YaRN, MTP, vision, MoE tiering | Compiled · Needs testing |
| **Qwen3.6-35B-A3B** | `qwen35moe` | 262K, MTP, vision, resident MoE | Compiled · Needs testing |
| **Qwen3.8-27B** | `qwen35` | 262K, DFlash2 / MTP, vision, dense | Compiled · Needs testing |
| **Gemma 4** (12B / 26B-A4B / 31B) | `gemma4` | 262K, assistant drafter, F8 scales, vision (26B/31B) | Compiled · Needs testing |
| **DeepSeek-V4.1-Flash** | `deepseek41` | 1M, DSpark, Engram, DSML tools, vision | Compiled · Needs testing |
| **Hy4-flash** | `hy4flash` | 1M, DFly2, MLA + sliding window, vision | Compiled · Needs testing |
| **ERNIE-5.5-Flash** | `ernie55` | 1M, DSpark, HCA + MLA-DSA, XML tools | Compiled · Needs testing |
| **GLM-5.3-Flash** | `glm5next` | KDA + sparse MLA, next-n drafter | Compiled · Needs testing |

### Tested locally (Windows, RTX 3080 10 GB)

- **Qwen4-35B-A3B** (`qwen4exp`) — Swift Q4_K and public NVFP4 (`e986e975`) via Basalt v3 zero-copy sidecar, `experts.layout v8` mixed-quant kernel parity, DFlash2 and MTP drafting, vision, cancellation, and prefix reuse. MXFP8 is verified on real expert blobs (not full-pack generation yet); Qwen4 STQ still awaits full-weight testing.
- **Inkling-2-Mini** (`inkling2`) — NVFP4-MX8 with dynamic RAM spill, DSpark (`spec=16`), vision with VRAM return, and checkpoint round-trip verification.

### Compiled, not yet verified on full weights

- **Muse Glimmer 1.5 30B** (`museglimmer` — kernel/unit parity verified on `sm_86`), **Qwen3.8-Flash-Next** (`qwen4exp`), **Qwen3.6-35B-A3B** (`qwen35moe`), **Qwen3.8-27B** (`qwen35`), **Gemma 4** 12B / 26B-A4B / 31B (`gemma4`), **DeepSeek-V4.1-Flash** (`deepseek41`), **Hy4-flash** (`hy4flash`), **ERNIE-5.5-Flash** (`ernie55`), and **GLM-5.3-Flash** (`glm5next`).
- These adapters compile cleanly and pass unit/header/index checks, but have **not** yet been verified end-to-end on full weights on our single RTX 3080 10 GB test bench.

### Planned (not yet native)

- **Mistral 5 Nano** and full-weight testing for **Qwen4 STQ**.

> [!IMPORTANT]
> **Testers still needed.** We are actively looking for community test reports across all compiled models above (especially **Muse Glimmer 1.5**, **Gemma 4**, **DeepSeek-V4.1-Flash**, **Hy4-flash**, **ERNIE-5.5-Flash**, **GLM-5.3-Flash**, and **Qwen3.8 / 3.6**) as well as other GPUs (4–24 GB Ampere, Ada `sm_89`, dual-GPU setups, and bare-metal Linux). Share throughput, VRAM/RAM usage, placement, or load errors via [**Submit a model or hardware report**](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/new?template=hardware.yml).

See [docs/compatibility.md](docs/compatibility.md) for formats, KV modes, verification commands, and limits.

## What's new in v0.3.0-beta.2

- **Muse Glimmer 1.5 30B (`museglimmer`) native adapter:** dense 52-layer architecture supporting NVFP4, MXFP8, and STQ (`PAIR1`), FP16 / INT8 / FP8 / NVFP4 KV, DFlash2 drafting, ViT-G/14 dynamic vision, split across up to 8 GPUs, `sm_86`/`sm_89` staged prompt attention, converter tooling, and dialect/template/vision tests.
- **Long-context & Windows WDDM stability (verified 4K → 256K + 256K park/restore on RTX 3080 10 GB / 32 GB RAM):**
  - Unified `KvArena` in `src/core/` with upfront DXGI non-local & host RAM reservation for elastic host KV growth across `FileExpertSource` and `ExpertTier` (fixes `192K+` KV refusals and shared-VRAM exhaustion: WDDM shared usage at 128K dropped `15,528 → 11,068 MiB`, at 256K stayed at `12,352 MiB`).
  - Desktop-safe default Windows RAM reserve (`4 GiB` on ≥24 GB RAM, `3 GiB` on ≥12 GB RAM, overridable via `--ram-reserve-mib`) and `Private Bytes` cut from `26.3 → 11.6 GiB` at 256K.
  - Bounded `PrefetchVirtualMemory` batches (`1 MiB × 16`) with pre-reclaim `RAM guard` throttling (NVMe queue spikes `250–251 → 1–10`, single peak `74`).
  - `THREAD_PRIORITY_BELOW_NORMAL` for Windows CPU expert-pool workers so DWM and input preempt smoothly, and accurate `host KV` refusal diagnostics instead of generic `KV pool has no room` messages.

## Inside the engine

- **[Unified GPU memory budget](include/basalt/core/gpu_mem_info.hpp)** — all 10 native adapters and vision encoders share a WDDM/DXGI-aware local VRAM budget, host-KV-aware non-local pin budget, desktop-safe RAM reserve, WDDM auto prefill ceiling, and zero-abort MMQ fallback on ≤12 GB cards.
- **[Basalt v3 zero-copy sidecar & mixed quants](docs/model-file.md)** — modern packs convert into a lightweight v3 sidecar (~11% of source size instead of duplicating experts) with `experts.layout v8` per-expert mixed quantization and SHA-256 verification.
- **[Ampere MoE scheduler & CUDA kernels](src/models/qwen4exp/)** — overlapped high-priority PCIe staging, SM-adaptive staging concurrency (`RuntimePolicy`), SSD-vs-RAM aware `LayerCost` scheduling, and calibrated CPU/GPU balance derived automatically from measured hardware limits (no per-GPU hardcoded tables). On compatible Qwen4 packs, DFlash2 and MTP propose multiple tokens verified together.
- **[Conversation reuse](src/models/qwen4exp/)** — reuse matching prompt prefixes and saved model state so chat and coding agents return to earlier branches without reprocessing the whole conversation.

## Download

[**v0.3.0-beta.2**](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/tag/v0.3.0-beta.2) · Latest beta · Python 3.12 x64

| Platform | Native CUDA target | Portable package | Checksum |
| :--- | :--- | :--- | :--- |
| **Windows x64** | SM 86 · 89 | [**Download ZIP**](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/download/v0.3.0-beta.2/Basalt-Ampere-Next-v0.3.0-beta.2-windows-x64.zip) · 564 MiB | [SHA-256](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/download/v0.3.0-beta.2/Basalt-Ampere-Next-v0.3.0-beta.2-windows-x64.zip.sha256) |
| **Linux x64** | SM 86 | [**Download ZIP**](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/download/v0.3.0-beta.2/Basalt-Ampere-Next-v0.3.0-beta.2-linux-x64.zip) · 106 MiB | [SHA-256](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/download/v0.3.0-beta.2/Basalt-Ampere-Next-v0.3.0-beta.2-linux-x64.zip.sha256) |

Extract the ZIP into a new folder. Model weights are separate. For native inference, check the [GPU and driver requirements](docs/platforms.md). Previous releases ([v0.3.0-beta.1](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/tag/v0.3.0-beta.1), [v0.2.0-rc2](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/tag/v0.2.0-rc2), [v0.2.0-rc1](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/tag/v0.2.0-rc1), [v0.1.0](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/tag/v0.1.0)) remain available for rollback.

## Quick start

From the extracted folder, start the model library:

```sh
python launch.py --allow-downloads
```

Open **[Models](http://127.0.0.1:19940/library)**, choose a model from Hugging Face, check the memory estimate and try a prompt. To use a model you already have, run this instead:

```sh
python launch.py --model "path/to/model.basalt" --alias local
```

Point your OpenAI-compatible client at `http://127.0.0.1:19940/v1` and select `local`. The first request loads the weights. Inference runs on your machine.

### Which runtime do I need?

The dashboard and API are shared. Only `.basalt` packs use the native engine. For other formats, install the matching runtime **before** starting the library.

| Model format | Runtime | Setup |
| :--- | :--- | :--- |
| `.basalt` | Basalt · NVIDIA CUDA | Included |
| `.gguf` | llama.cpp · CPU or CUDA | `python launch.py --install llama` |
| `.safetensors` | Transformers · CPU | `python launch.py --install transformers` |

## Explore the project

[Model compatibility](docs/compatibility.md) · [GPU configuration](docs/configuration/gpus.md) · [Build and test](docs/building.md) · [Report your GPU](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/new?template=hardware.yml)

## Credits and license

Maintained independently by [Nevern1y](https://github.com/Nevern1y). Built on [BasaltFit-Ampere](https://github.com/migk153/BasaltFit-Ampere/tree/24c93d645bda8424a81d4783cd6bd27a9692b0e2), [Basalt-RTX40](https://github.com/FahadAlAlawi/basalt-RTX40) and [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo. Thanks to [@sacgsxr](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/1) for Linux fixes and dual-GPU testing.

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_LICENSES) · [NVIDIA CUDA terms](https://docs.nvidia.com/cuda/eula/index.html). Model weights have separate licenses.
