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
  <a href="docs/building.md">Build from source</a> &nbsp; · &nbsp;
  <a href="#contributors">Contributors</a> &nbsp; · &nbsp;
  <a href="#community-testers">Community Testers</a>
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
  Native .basalt packages: Windows x64 (SM 86 / 89) or Ubuntu 24.04 x64 (SM 86) &nbsp; · &nbsp; Python 3.12 x64
</p>

## Why Basalt Ampere Next?

**What can you run on the GPU you already own?**

Basalt Ampere Next is an independent fork of [Basalt](https://github.com/jesdga95/basalt). We work inside the inference engine, from the CUDA kernels that multiply quantized weights to the scheduler that decides which parts of a model stay on the GPU. The goal is to make large models practical for local chat and coding agents on everyday PCs.

A mixture-of-experts model uses only some of its experts for each token. We keep frequently used experts in VRAM and move others to system RAM, leaving room for the conversation.

## What's new in v0.3.0-beta.6

- **[Compressed KV](docs/models/museglimmer.md#single-gpu-kv-profiles-atx-compact):** pass `--kv compressed` to use K7/V6 with an INT8 tail and an FP16 sink on supported single-GPU dense models. FP16 remains the default. Compression can change answers. K4/V4 and Adaptive LSA remain experimental.
- **[Muse Glimmer ATX Compact](docs/models/museglimmer.md#atx-compact-one-windows-run-per-profile):** both FP16 and compressed KV generated 64 tokens after a 256,000-token input on one RTX 3080 10 GiB. In that run compression improved long-context decode but slowed long prefill. The compressed profile retrieved all four test keys from 32K through 256K.
- **Dense memory:** the default VRAM reserve is 384 MiB on Windows/WSL2 and 256 MiB on native Linux. Explicit limits are respected or rejected, not silently raised. MoE retains its own policy.
- **Cancellation:** the Windows test confirmed a 397 ms prefill stop, reuse of 36,608 positions and zero residual process-local VRAM after exit. The monitor ended the test when external Windows GPU use rose by 803 MiB, before the resumed answer finished.

## Supported models & testing status

Basalt Ampere Next builds **10 native CUDA adapters** (`BASALT_MODELS=all`). The shared launcher also supports [compatible GGUF and Safetensors models](docs/compatibility.md#backend-boundaries) through optional runtimes.

| Model | Adapter | Key capabilities | Status |
| :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** | `qwen4exp` | Swift Q4_K, NVFP4 (v3 sidecar), `experts.layout v8`, DFlash2 / MTP, vision | **Verified locally** |
| **Inkling-2-Mini** | `inkling2` | NVFP4-MX8, dynamic RAM spill, DSpark (`spec=16`), vision, checkpoints | **Verified locally** |
| **Muse Glimmer 1.5 30B** | `museglimmer` | Streamed dense weights, NVFP4 / MXFP8 / STQ (`PAIR1`), [native GGUF import](docs/model-file/museglimmer.md#atx-compact-gguf), DFlash 2, vision, split up to 8 GPUs | STQ and ATX Compact on one RTX 3080 · [community split report](#contributors) |
| **Qwen3.8-Flash-Next** | `qwen4exp` | 262K+ YaRN, MTP, vision, MoE tiering | [Community text generation on two RTX 3090s, beta.4](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/10) |
| **Qwen3.6-35B-A3B** | `qwen35moe` | 262K, MTP, vision, resident MoE | Compiled · Needs testing |
| **Qwen3.8-27B** | `qwen35` | 262K, DFlash2 / MTP, vision, dense | Compiled · Needs testing |
| **Gemma 4 26B-A4B NVFP4-F8** | `gemma4` | Text generation, FP16 KV, assistant drafter (`--spec 7`) on Windows beta.2 | [**Community verified — RTX 3060 12 GB**](docs/compatibility.md#gemma-4-on-rtx-3060) |
| **Gemma 4** (12B / 31B) | `gemma4` | 262K, assistant drafter, F8 scales, vision (31B) | Compiled · Needs testing |
| **DeepSeek-V4.1-Flash** | `deepseek41` | 1M, DSpark, Engram, DSML tools, vision | Compiled · Needs testing |
| **Hy4-flash** | `hy4flash` | 1M, DFly2, MLA + sliding window, vision | Compiled · Needs testing |
| **ERNIE-5.5-Flash** | `ernie55` | 1M, DSpark, HCA + MLA-DSA, XML tools | Compiled · Needs testing |
| **GLM-5.3-Flash** | `glm5next` | KDA + sparse MLA, next-n drafter | Compiled · Needs testing |

### Tested locally (Windows, RTX 3080 10 GB)

- **Qwen4-35B-A3B** (`qwen4exp`) — Swift Q4_K and public NVFP4 (`e986e975`) via Basalt v3 zero-copy sidecar, `experts.layout v8` mixed-quant kernel parity, DFlash2 and MTP drafting, vision, cancellation, and prefix reuse. MXFP8 is verified on real expert blobs (not full-pack generation yet); Qwen4 STQ still awaits full-weight testing.
- **Inkling-2-Mini** (`inkling2`) — NVFP4-MX8 with dynamic RAM spill, DSpark (`spec=16`), vision with VRAM return, and checkpoint round-trip verification.
- **[Muse Glimmer 1.5 30B](docs/models/museglimmer.md)** (`museglimmer`) — Unbound STQ 3.50 / Attn4.00 with INT8 KV, DFlash 2 and dynamic vision. [ATX Compact](docs/model-file/museglimmer.md#atx-compact-gguf) was tested with text, FP16 and K7/V6 KV, up to 256,000 input tokens and no drafter.

### Compiled, not yet verified locally on full weights

- **Qwen3.8-Flash-Next** (`qwen4exp`), **Qwen3.6-35B-A3B** (`qwen35moe`), **Qwen3.8-27B** (`qwen35`), **Gemma 4** 12B / 31B (`gemma4`), **DeepSeek-V4.1-Flash** (`deepseek41`), **Hy4-flash** (`hy4flash`), **ERNIE-5.5-Flash** (`ernie55`), and **GLM-5.3-Flash** (`glm5next`).
- These adapters compile cleanly and pass unit/header/index checks, but have **not** yet been verified end-to-end on full weights on our single RTX 3080 10 GB test bench.

### Planned (not yet native)

- **[Mistral 5 Nano Preview (NemoChonk 95B)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** is not a native adapter in this release.
- **Qwen4 STQ** still needs full-weight testing.

> [!IMPORTANT]
> **Testers still needed.** We are actively looking for community test reports across all compiled models above (especially **Muse Glimmer 1.5**, **Gemma 4**, **DeepSeek-V4.1-Flash**, **Hy4-flash**, **ERNIE-5.5-Flash**, **GLM-5.3-Flash**, and **Qwen3.8 / 3.6**) as well as other GPUs (4–24 GB Ampere, Ada `sm_89`, dual-GPU setups, and bare-metal Linux). Share throughput, VRAM/RAM usage, placement, or load errors via [**Submit a model or hardware report**](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/new?template=hardware.yml).

See [docs/compatibility.md](docs/compatibility.md) for formats, KV modes, verification commands, and limits.

## Inside the engine

- **[Unified GPU memory budget](include/basalt/core/gpu_mem_info.hpp)** — all 10 native adapters and vision encoders share a WDDM/DXGI-aware local VRAM budget, host-KV-aware non-local pin budget, desktop-safe RAM reserve, WDDM auto prefill ceiling, and zero-abort MMQ fallback on ≤12 GB cards.
- **[Basalt v3 zero-copy sidecar & mixed quants](docs/model-file.md)** — modern packs convert into a lightweight v3 sidecar (~11% of source size instead of duplicating experts) with `experts.layout v8` per-expert mixed quantization and SHA-256 verification.
- **[Ampere MoE scheduler & CUDA kernels](src/models/qwen4exp/)** — overlapped high-priority PCIe staging, SM-adaptive staging concurrency (`RuntimePolicy`), SSD-vs-RAM aware `LayerCost` scheduling, and calibrated CPU/GPU balance derived automatically from measured hardware limits (no per-GPU hardcoded tables). On compatible Qwen4 packs, DFlash2 and MTP propose multiple tokens verified together.
- **[Conversation reuse](src/models/qwen4exp/)** — reuse matching prompt prefixes and saved model state so chat and coding agents return to earlier branches without reprocessing the whole conversation.

## Download

[**v0.3.0-beta.6**](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/tag/v0.3.0-beta.6) · Python 3.12 x64

| Platform | Native CUDA target | Portable package | Checksum |
| :--- | :--- | :--- | :--- |
| **Windows x64** | SM 86 · 89 | [**Download ZIP**](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/download/v0.3.0-beta.6/Basalt-Ampere-Next-v0.3.0-beta.6-windows-x64.zip) | [SHA-256](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/download/v0.3.0-beta.6/Basalt-Ampere-Next-v0.3.0-beta.6-windows-x64.zip.sha256) |
| **Ubuntu 24.04 x64** | SM 86 | [**Download ZIP**](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/download/v0.3.0-beta.6/Basalt-Ampere-Next-v0.3.0-beta.6-linux-x64.zip) | [SHA-256](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/download/v0.3.0-beta.6/Basalt-Ampere-Next-v0.3.0-beta.6-linux-x64.zip.sha256) |

Verify the ZIP against its SHA-256 file, then extract it into a **new folder**. Keep the launcher and engine together. You can reuse existing model files; weights are not included. Windows bundles the CUDA runtime libraries. Linux needs CUDA 13 runtime libraries and cuBLAS. See [platform requirements](docs/platforms.md#release-archives) or [roll back to beta.5](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/tag/v0.3.0-beta.5).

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

## Contributors

Thanks to the people who brought hardware we don't have on our test bench, shared reproducible results and contributed the fixes.

| Contributor | Contribution | Test system |
| :--- | :--- | :--- |
| [**@Sergey-LIC**](https://github.com/Sergey-LIC) | [Pipelined Muse Glimmer across two GPUs](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/4), [fixed GGUF pack creation](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/5), [specialized STQ rates](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/8) and contributed [INT8 prefill](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/9). | Ubuntu 24.04 · 2 × RTX 3090 |
| [**@sacgsxr**](https://github.com/sacgsxr) | [Fixed the Linux build and tested peer and split modes](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/1) on two different Ampere GPUs. | Linux · RTX 3080 12 GB + RTX 3060 12 GB |

**From Sergey's [original benchmark](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/4):** overlapping prompt chunks raised prefill from 1,346 to 2,195 tokens/s on a 15.8K-token prompt with `--spec 4`. Decode stayed at about 49 tokens/s. These figures describe that two-card configuration, not a single RTX 3080 or the ATX pack.

## Community Testers

- [**@bassi-corner**](https://github.com/bassi-corner) tested [Gemma 4 26B-A4B NVFP4-F8 on an RTX 3060 12 GB](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/6) and confirmed that the beta.4 repeat reused 604 of 607 tokens.
- [**@Sugoi-TI**](https://github.com/Sugoi-TI) measured [Qwen3.8-Flash-Next on two RTX 3090s](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/10). The per-expert timings and CUDA resource comparison helped isolate the slow Linux peer build.

## Credits and license

Maintained independently by [Nevern1y](https://github.com/Nevern1y). Built on [BasaltFit-Ampere](https://github.com/migk153/BasaltFit-Ampere/tree/24c93d645bda8424a81d4783cd6bd27a9692b0e2), [Basalt-RTX40](https://github.com/FahadAlAlawi/basalt-RTX40) and [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo.

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_LICENSES) · [NVIDIA CUDA terms](https://docs.nvidia.com/cuda/eula/index.html). Model weights have separate licenses.
