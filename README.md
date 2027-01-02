<p align="center">
  <img src="assets/ampere-next.png" alt="Basalt Ampere Next - Local LLM inference on Windows and Linux for NVIDIA Ampere and Ada GPUs" width="100%">
</p>

<p align="center">
  <strong>Fast local inference for large MoE and dense LLMs on consumer NVIDIA Ampere and Ada GPUs.</strong>
</p>

<p align="center">
  <a href="https://github.com/Nevern1y/Basalt-Ampere-Next/releases"><img src="https://img.shields.io/github/v/release/Nevern1y/Basalt-Ampere-Next?include_prereleases&style=flat&color=84cc16&label=release" alt="Latest release"></a>
  <a href="https://github.com/Nevern1y/Basalt-Ampere-Next/releases"><img src="https://img.shields.io/github/downloads/Nevern1y/Basalt-Ampere-Next/total?style=flat&color=2dd4bf&label=downloads" alt="Total downloads"></a>
  <a href="https://github.com/Nevern1y/Basalt-Ampere-Next/stargazers"><img src="https://img.shields.io/github/stars/Nevern1y/Basalt-Ampere-Next?style=flat&color=38bdf8" alt="GitHub stars"></a>
  <img src="https://img.shields.io/badge/CUDA%2013-sm__80%20%7C%20sm__86%20%7C%20sm__89-76b900?style=flat" alt="CUDA 13 sm_80 sm_86 sm_89">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Nevern1y/Basalt-Ampere-Next?style=flat&color=64748b" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &middot;
  <a href="#benchmarks">Benchmarks</a> &middot;
  <a href="#models">Models</a> &middot;
  <a href="#documentation">Documentation</a> &middot;
  <a href="#contributors">Contributors</a> &middot;
  <a href="https://github.com/Nevern1y/Basalt-Ampere-Next/issues">Issues</a>
</p>

<p align="center">
  <a href="https://github.com/Nevern1y/Basalt-Ampere-Next/releases/latest">
    <img src="https://img.shields.io/badge/Windows%20x64-Portable%20ZIP-84cc16?style=for-the-badge&logo=windows&logoColor=0f172a" alt="Download Windows x64 ZIP">
  </a>
  &nbsp;
  <a href="https://github.com/Nevern1y/Basalt-Ampere-Next/releases/latest">
    <img src="https://img.shields.io/badge/Linux%20x64-Portable%20ZIP-2dd4bf?style=for-the-badge&logo=linux&logoColor=0f172a" alt="Download Linux x64 ZIP">
  </a>
</p>

---

## Why Basalt Ampere Next?

Basalt Ampere Next is an independent fork built on [Basalt 0.12.0](https://github.com/jesdga95/basalt), [Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) (`v0.12.0-ampere.4`), and [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (`v0.12.0-ada.4`). The goal is practical local chat and coding on everyday NVIDIA Ampere (`sm_86`, `sm_80`) and Ada (`sm_89`) cards, especially 10 GB to 24 GB desktops running Windows or Linux x64.

What this fork adds on top of the upstream Ampere engine:

- **One-folder portable setup and model library (`/library`):** check VRAM/RAM fit before loading, opt in to downloads from Hugging Face, or point the launcher at local `.basalt`, `.gguf`, and `.safetensors` files behind one OpenAI- and Anthropic-compatible API.
- **Dense EXL3 with exact DFlash 2 drafting:** run 30B dense weights (`1.5` to `4.0 bpw`) and a 5-layer DFlash 2 drafter completely inside 10 GB VRAM using read-only mapped BF16 embeddings and zero PCIe weight spill.
- **Opt-in compressed KV (`--kv compressed`):** `K7/V6` with an FP16 sink and an INT8 recent tail for long contexts up to 256K on supported single-GPU dense models. `FP16` stays the exact default with no silent accuracy loss.
- **Desktop-safe VRAM floors and clean cancellation:** default dense reserves of 384 MiB on Windows/WSL2 and 256 MiB on native Linux keep desktop apps responsive and return VRAM cleanly after cancelled requests.
- **MoE RAM offloading and multi-GPU modes:** keep hot experts in VRAM while cold experts run from system RAM or across peer GPUs (`peer`, `split`, `tensor`, `pool`).

## Benchmarks

Measured locally on a single **NVIDIA RTX 3080 10 GiB** (`sm_86`, PCIe 3.0 x16, Ryzen 7 5700X, 31 GiB RAM, Windows 11, driver 621.47, CUDA 13.5) with the v1.0.0 release build (`66d9d57e68`):

| Workload | Context | Settings | Prefill | Decode | Notes |
| --- | ---: | --- | ---: | ---: | --- |
| **Muse Ora 1.9 bpw EXL3** | 4K | `--kv compressed --spec 0` | ~900 t/s | 52.35 t/s | 6.66 GiB weights on GPU, 0 MiB spill |
| **Muse Ora 1.9 bpw EXL3** | 4K | `--kv compressed --spec 16` | ~900 t/s | **122.45 t/s** (peak **161.3**) | **3,840/3,840 bit-exact** vs `--spec 0`, 2,046 MiB free VRAM |
| **Muse Ora 1.9 bpw EXL3** | 32K / 64K | `--kv compressed --spec 16` | 770.6 / 562.4 t/s | 62.07 / 50.35 t/s | NIAH exact pass at 32K and 64K |
| **Muse Ora 1.9 bpw EXL3** | 128K / 256K | `--kv compressed --spec 16` | 402.0 / 257.6 t/s | 30.84 / 17.00 t/s | NIAH **4/4 exact pass** (32K to 256K), 0 dropped frames |
| **Muse Glimmer 1.5 ATX Compact** | 33K | `--kv fp16 --spec 0` | 760.1 t/s | 22.94 t/s | Streams 1 FFN matrix, 830 MiB free VRAM |
| **`I8_F32` 7-column output head** | kernel | `2048 -> 248320`, `T=7` | - | **0.85 ms** (was 5.63 ms) | **6.66x speedup** (PR #11), 56.9M bitwise-matched outputs |

Notes on accuracy and test coverage:

- **1.9 bpw EXL3 trade-off:** `1.9 bpw` is tuned for fitting a 30B dense model and drafter into 10 GB VRAM. Coding accuracy is lower than `2.5+ bpw`, STQ, or ATX Compact, so choose higher bitrates when your GPU has headroom.
- **KV compression parity:** on a 2,048-row post-seal code/docs check against `FP16`, `--kv compressed` (`K7/V6`) measured `Mean KL = 0.0093` (`97.95%` Top-1) on Ora EXL3 and `Mean KL = 0.0148` (`97.90%` Top-1) on ATX Compact.
- **Hardware not tested on this bench:** dual RTX 3090 end-to-end throughput, physical Ada (`sm_89`) execution, bare-metal Linux (verified on WSL2 Ubuntu 24.04), and 6 GB laptop GPUs. Community reports are tracked in [docs/compatibility.md](docs/compatibility.md) and [Issues](https://github.com/Nevern1y/Basalt-Ampere-Next/issues).

## Quick start

### Requirements

- Windows 10 1903+ x64 or Linux x86-64 (AVX2 CPU; prebuilt Linux archives target Ubuntu 24.04 / glibc 2.38+).
- NVIDIA Ampere (`sm_86`, `sm_80`) or Ada (`sm_89`) GPU with driver R580+ and CUDA 13 support.
- Python 3.12 x64 (production Python dependencies and CUDA 13 runtime libraries are bundled in the portable ZIPs).

### Run from a portable release ZIP

1. Download the Windows x64 or Linux x64 archive and its `.sha256` file from [Releases](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/latest).
2. Verify the SHA-256 checksum and extract into a fresh folder.
3. Start the local launcher and web library:

```sh
# Windows
Start-Basalt-Next.cmd --library path\to\models

# Linux
sh Start-Basalt-Next.sh --library path/to/models
```

Open **http://127.0.0.1:19940/library** to pick a model, check the memory estimate, and start chatting. Downloads from Hugging Face stay disabled unless you pass `--allow-downloads`.

To serve a local `.basalt` file in API-only mode:

```sh
python launch.py --model path/to/model.basalt --alias local --no-ui
```

Point any OpenAI-compatible client at `http://127.0.0.1:19940/v1` with model `local`, or test directly:

```sh
curl -sS http://127.0.0.1:19940/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"local","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32}'
```

You can also run `bin/basalt doctor` (`.\bin\basalt.exe doctor` on Windows) to verify your driver, GPU, cuBLAS, and environment before loading a model.

### Optional runtimes

The web UI and API are shared across formats. Only `.basalt` packs use the native CUDA engine:

| Model format | Runtime | Setup |
| --- | --- | --- |
| `.basalt` | Basalt native CUDA | Included |
| `.gguf` | llama.cpp (CPU or CUDA) | `python launch.py --install llama` |
| `.safetensors` | Transformers (CPU) | `python launch.py --install transformers` |

### Build from source

Install the pinned Python environment with `uv sync`, then build for one CUDA architecture per binary (`80` for A100/A30, `86` for RTX 30-series / RTX A-series, `89` for RTX 40-series):

```sh
# Windows (x64 Visual Studio 2022 Developer Prompt, SM86 by default)
Build-Windows.cmd

# Linux (GCC 13+, CUDA 13, CMake 3.24+, Ninja)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=all
cmake --build build --target basalt basalt-device basalt-vision basalt-bench
```

See [docs/building.md](docs/building.md) for selective model builds (`-DBASALT_MODELS=...`) and multi-arch peer options.

## Models

The default build (`-DBASALT_MODELS=all`) compiles every model below except the deprecated Qwen3.6-35B-A3B (available via `-DBASALT_MODELS=qwen35moe`).

| Model | Context | Drafter | Images | Pack | Precision |
| --- | --- | --- | --- | --- | --- |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DMTP, DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs), [EXL3](docs/models/museglimmer-exl3.md)) | [precision](docs/precision/museglimmer.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Hy4.1-flash](docs/models/hy41-flash.md) | 1M | DFly2.1 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4.1-flash-Basalt) ([STQ](docs/models/hy41-flash.md#community-stq-packs)) | [precision](docs/precision/hy41-flash.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs), [STQ](docs/models/hy4-flash.md#community-stq-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |

Every model reads text and PDF documents. Video input is supported on Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B, and Muse Glimmer 1.5 with `--vision dynamic` and [FFmpeg libraries](docs/platforms.md#ffmpeg-for-video). See [docs/models/index.md](docs/models/index.md) for pack formats, context limits, and multi-GPU modes.

## Documentation

- **Running and configuration:** [running](docs/running.md), [configuration](docs/configuration/index.md), [GPU placement and multi-GPU](docs/configuration/gpus.md), [API reference](docs/api.md), [platforms](docs/platforms.md), [compatibility and field reports](docs/compatibility.md).
- **Models and formats:** [model comparison](docs/models/index.md), [Muse EXL3 guide](docs/models/museglimmer-exl3.md), [the `.basalt` file](docs/model-file.md), [precision reports](docs/precision/index.md).
- **Building and releases:** [building from source](docs/building.md), [changelog](docs/changelog/index.md), [1.0.0 notes](docs/changelog/1.0.0.md), [contributing](CONTRIBUTING.md).

## Contributors

Thanks to everyone who sent PRs, tested hardware we do not have on our desk, and tracked down subtle bugs:

| Contributor | Contribution | Hardware / context |
| --- | --- | --- |
| [@Sergey-LIC](https://github.com/Sergey-LIC) | Pipelined dual-GPU Muse Glimmer ([#4](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/4)), GGUF pack fixes ([#5](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/5)), specialized STQ rates ([#8](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/8)), INT8 prefill ([#9](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/9)) | Ubuntu 24.04, 2x RTX 3090 |
| [@sacgsxr](https://github.com/sacgsxr) | Linux build fixes and asymmetric multi-GPU peer/split testing ([#1](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/1)) | Linux, RTX 3080 12 GB + RTX 3060 12 GB |
| [@deni2312](https://github.com/deni2312) | Read-once multi-column `I8_F32` MMVQ kernel and parity suite ([#11](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/11)) | Output head 6.66x faster at T=7 |
| [@gabrielemantovani](https://github.com/gabrielemantovani) | Documentation link fixes ([#13](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/13)), ATX Compact benchmarks ([#14](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/14)), quantized DFlash 2 load report ([#15](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/15)) | Windows 11, RTX 3080 10 GB |
| [@Sugoi-TI](https://github.com/Sugoi-TI) | Dual-GPU peer/split per-expert timing analysis on Qwen3.8-Flash-Next ([#10](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/10)) | 2x RTX 3090 24 GB |
| [@bassi-corner](https://github.com/bassi-corner) | Gemma 4 26B-A4B verification and prefix-reuse testing ([#6](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/6)) | RTX 3060 12 GB |

Have an RTX 3060, 3090, 40-series, A-series, or dual-GPU rig? Share reproducible runs or bug reports in [Issues](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/new/choose).

## Credits and license

Maintained by [Nevern1y](https://github.com/Nevern1y). Built on the work of the broader Basalt ecosystem:

- **Upstream and sibling forks:** [Basalt](https://github.com/jesdga95/basalt) by Jesus Gulfo (`jesdga95`), [Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) (`dunkman`), [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (`KurrynDev13`), [Yash456k/Basalt-Ada](https://github.com/Yash456k/Basalt-Ada) (EXL3 dense kernels and coupled stochastic tree proposals), [ArminWylin/Basaltere](https://github.com/ArminWylin/Basaltere), [FahadAlAlawi/basalt-RTX40](https://github.com/FahadAlAlawi/basalt-RTX40), and [pirosap/Basalt-Ampere-Split](https://github.com/pirosap/Basalt-Ampere-Split).
- **Adapted code and kernels:** [Strata](https://github.com/Niko1221/Strata) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), and [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0).
- **Models and checkpoints:** Qwen, DeepSeek, Tencent, Thinking Machines Lab, Baidu, Google, Mistral AI, Meta, Unsloth, NVIDIA, QUASAR-QAT, z-lab, and LatentPort, each under its own model card license.

Licensed under the [MIT License](LICENSE). Third-party notices are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
