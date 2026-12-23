<p align="center"><img src="assets/ampere-next.png" alt="Basalt Ampere Next — Qwen4 on NVIDIA RTX 30 series, Windows x64" width="100%"></p>

<p align="center">
  <a href="https://github.com/Nevern1y/Basalt-Ampere-Next/releases/download/v0.1.0/Basalt-Ampere-Next-v0.1.0-windows-x64-sm86.zip"><strong>Download for Windows x64</strong></a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp; · &nbsp;
  <a href="#build-from-source">Build</a> &nbsp; · &nbsp;
  <a href="https://github.com/Nevern1y/Basalt-Ampere-Next/issues/new?template=hardware.yml">Report your GPU</a>
</p>

**Basalt Ampere Next** runs Qwen4 MoE models locally on Windows or Linux using one or two NVIDIA RTX 30 (Ampere, `sm_86`) or RTX 40 (Ada, `sm_89`) GPUs and system RAM. It serves an OpenAI-compatible API for coding agents, tools and chat, even when the model is larger than VRAM.

The goal is faster **single-user generation** on Ampere cards with up to 12 GB of VRAM, without giving up long conversations. Tested on an **RTX 3080 10 GB with 32 GB RAM** (Windows) and on **Linux with an RTX 3080 12 GB plus an RTX 3060 12 GB** ([two GPUs](#two-gpus), [Linux build](#linux)). Other RTX 30 configurations still need hardware reports.

## Quick start

1. Install [Python 3.12 x64](https://www.python.org/downloads/windows/) with the `py` launcher, [Visual C++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe) and an NVIDIA driver compatible with CUDA 13.5. Use an x64 CPU with AVX2.
2. Extract the **Windows ZIP** from [Releases](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/tag/v0.1.0) into a writable folder. The ZIP includes the engine, CUDA runtime libraries and Python packages. No CUDA Toolkit or `pip install` is needed for this build.
3. Open **Command Prompt** in that folder. Replace the example path with your own `.basalt` file:

```bat
Start-Basalt-Next.cmd --model "D:\Models\Swift.basalt" --alias local --scenario agent
```

Open [the local dashboard](http://127.0.0.1:19940/) or point your client at **`http://127.0.0.1:19940/v1`**, model **`local`**. The first request loads the model. Stop with `Ctrl+C`.

```bat
curl.exe http://127.0.0.1:19940/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"local\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 + 25? Answer with digits only.\"}],\"enable_thinking\":false,\"temperature\":0,\"max_tokens\":32}"
```

> **Bring your own weights.** This release targets `qwen4exp` packs, not raw GGUF, Safetensors or FITQ. Tested: Swift-Max-v3-Q4 (Q4_K experts, Q4_K/Q6_K down, Q6_K head) and Qwen3.8-Flash-Next with vision (Q8_0 head). See the [Flash-Next pack catalog](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) for available variants. A `.basalt` extension alone does not guarantee compatibility. The public [Swift NVFP4/MXFP8 files](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-Basalt) are **not** the Q4 test pack.

## What changes in Next?

- **Hybrid MoE:** schedules experts across CPU, VRAM and PCIe using measured costs. Auto tunes workers, expert placement and context against available memory.
- **Generation:** adaptive DFlash2 blocks on compatible packs, target verification and a specialized Q6_K output kernel for wide windows.
- **Agent sessions:** reuses matching prefixes and recurrent checkpoints when switching branches. Supports streaming, Responses, parallel tool calls, JSON Schema and images with a compatible projector.

| Scenario | Use it for |
|---|---|
| `agent` | Coding tools and switching between conversations. Start here. |
| `interactive` | Chat while other applications share the GPU. |
| `low-ram` | Less host memory spent on parked conversations. |
| `benchmark` | Controlled runs without the conversation cache. |

Use `--max-context N` for an explicit limit, `--spec 0` for plain decode, or `--help` for all options. If a requested context cannot fit, the launcher can refuse it rather than silently shrink it. More clients do not automatically mean more GPU slots.

## Benchmarks

**One RTX 3080 10 GB · Ryzen 7 5700X · 32 GB RAM · PCIe 3.0 ×16 · Windows 11 · Swift-Max-v3-Q4 · INT8 KV**

New completion tokens per second, one client. A = previous internal Next Portable; B = Generation, the engine behind this first public release. These are **not** comparisons against upstream Basalt or llama.cpp.

| Workload | A | B |
|---|---:|---:|
| Mixed code, prose, reasoning and tools · Auto | 74.42 | **84.22** |
| 12 programming tasks · Auto | 88.87 | **101.13** |
| Agent history and tools · Auto | 80.16 | **91.32** |
| Long Python · 2,048 output tokens, warm | 131.57 | **151.56** |
| Mixed · speculation off | 64.54 | **69.08** |
| Mixed · fixed resources | 53.42 | 53.81 |

The mixed Auto gain ranged from **10.2% to 13.2%** over three paired runs. Fixed placement showed no clear gain. Outputs can differ: CPU and GPU quantize activations differently. These are throughput measurements, not a quality score or a promise of 150 tok/s across tasks.

<details>
<summary>Method, memory, long context and reproducibility</summary>

Each series ran in fresh processes in ABBA or BAAB order. Rate = total completion tokens divided by total server decode seconds. Input processing and number sequences are excluded. The long Python row follows shorter generations. The mixed run uses ten tasks capped at 128 tokens; coding uses twelve capped at 160. Eight of ten mixed task keys varied in output across runs. Auto chooses resources independently. The fixed run used 393,216 context, 1,096 GPU experts, 5 GiB resident expert RAM, 7 workers, spec 7 and no migrations.

In the final mixed series median time to first meaningful SSE delta was 502 → 446 ms and mean peak device usage was 8,917 → 8,911 MiB. In a separate retrieval test, the engine read **523,776 fresh tokens**. Returning after switching branches restored 352,000 tokens and required reading the rest again. This is not a 512K default or a speed claim for long-context generation.

For repeatability use `--reproducible` with identical explicit resources, `--adapt-swaps 0`, the same seed and the same history. Auto is not bitwise deterministic. The [per-request measurements](benchmarks/generation.csv) come from the pre-release engine, before the public version label, build-path cleanup and launcher packaging changes.

</details>

### Run it on your GPU

With the server running as `local`, open a second terminal in the same folder:

```bat
py -3.12 benchmark.py
```

Add `--suite code` or `--suite long` for the other workloads. For comparable runs restart the server between suites. The client sends synthetic prompts to loopback only and prints timings, not generated text. It never executes a tool call or uploads results.

**Using an RTX 3050, 3060, 3070, 3080 Ti or 3090?** [Share a hardware report](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/new?template=hardware.yml). Failed loads are useful too. Include the pack variant, VRAM, CPU, RAM and driver. Keep private prompts, keys and `state/` out of reports.

## Build from source

### Windows

Use an **x64 Native Tools Command Prompt for VS 2022**, MSVC with the C++ workload, CUDA Toolkit 13.5, CMake 3.24+ and Ninja on `PATH`. Set `CUDA_PATH` to the toolkit root. In the repository root:

```bat
py -3.12 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r requirements-windows.txt
Build-Windows.cmd
set "BASALT_PYTHON=%VIRTUAL_ENV%\Scripts\python.exe"
set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
Start-Basalt-Next.cmd --model "D:\Models\Swift.basalt" --alias local --scenario agent
```

The script builds `bin\basalt.exe` for `sm_86` and `qwen4exp`. Run these commands in a source checkout, not inside the release ZIP. The source tree includes upstream code, reference docs and community test fixtures for other models and platforms; they are not part of the tested Windows release.

### Linux

Tested on Ubuntu 24.04 x86-64 with GCC 13.3, CMake 3.28, CUDA Toolkit 13.0 and NVIDIA driver 580. You need GCC 13+, CMake 3.24+, **CUDA Toolkit 12.8 or newer** (an older `nvcc`, such as Ubuntu's `nvidia-cuda-toolkit` 12.0, is refused at configure), Python 3.12+ and an AVX2 CPU. If several toolkits are installed, point CMake at the new one:

```sh
export PATH=/usr/local/cuda-13.0/bin:$PATH
cmake -S . -B build -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc
cmake --build build -j2
```

The executables land in `bin/` (`basalt`, `basalt-bench`, `basalt-probe`, `basalt-vision`). `-DCMAKE_CUDA_ARCHITECTURES` defaults to `86`; pass `89` or `"86;89"` for Ada. Add `-DWERROR=ON` to make project warnings errors, as CI does.

> **The CUDA build is heavy.** `nvcc` needs about **6 GiB of RAM for the largest kernel files** (`dec_moe_peer_*.cu`) and each takes several minutes, so a full build takes a couple of hours on 2 cores. Use `-j1` or `-j2` on a machine with under 16 GB of free RAM, and do not run it under a memory limit below 6 GiB: `ptxas` is then throttled to a crawl instead of failing.

Run the tests, then start the server from a Python 3.12 environment (the server reads `bin/basalt` beside it):

```sh
ctest --test-dir build --output-on-failure          # `-L cpu` runs the tests that need no GPU
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
bin/basalt serve --config basalt_config.json        # or: bin/basalt serve MODEL.basalt
```

`basalt_config.json` is the [server config](docs/configuration/examples.md); the port is `server.port` of that file. The GPU tests use every CUDA device the process sees: on a machine that also holds a card of another architecture (an RTX 20-series, say), run `CUDA_VISIBLE_DEVICES=0,1 ctest ...` with the numbers of your `sm_86`/`sm_89` cards. The engine itself refuses cards of other architectures at start.

## Two GPUs

Two cards of `sm_86` or `sm_89` run one model together with `gpu` and `gpu-mode`. The first card listed is the main card; `nvidia-smi` numbers the cards. The engine never picks a mode for you, and `--gpu-plan` checks the choice without loading a model:

```sh
bin/basalt --model MODEL.basalt --tokens 1 --gpu 0,1 --gpu-mode peer --gpu-plan
```

| Mode | What the cards do | Use it when |
|---|---|---|
| `peer` | The main card runs every layer and decodes; the second card holds experts the main card cannot and computes their rows (and a share of each long prompt chunk). | A model does not fit the main card's VRAM: experts move from system RAM to the second card's VRAM. |
| `split` | The layers are divided between the cards; each holds its layers' weights, KV cache and experts, and the window crosses from one card to the next. | The cards are alike, or the model's layers are what does not fit one card. |

In a server config set `"gpu": "0,1", "gpu-mode": "peer"` (or `"split"`) in the model entry; on the command line pass `--gpu 0,1 --gpu-mode peer`. `--gpu-share 3,1` sets the cards' proportions. Details, refusals and the other modes: [GPUs](docs/configuration/gpus.md).

**Verified** on an RTX 3080 12 GB (main) plus an RTX 3060 12 GB, 31 GB RAM, driver 580.196.07, Linux 6.8, Qwen4-35B-A3B NVFP4 (`qwen4exp`, `--kv int8`, 8,192 context). Per-card placement as the engine prints it:

```
one card   gpus: RTX 3080 (nvidia-smi 0)                       experts: VRAM 7.4 GiB (44%), RAM 9.5 GiB (56%)
peer       gpus: peer; RTX 3080 (nvidia-smi 0) main, share 0.72; RTX 3060 (nvidia-smi 1) peer, share 0.28 (bandwidth)
           gpus: RTX 3080 dense, KV, 4497 experts (7.4 GiB); RTX 3060 5743 experts (9.5 GiB)    all 10240 experts on the GPUs, RAM 0
split      gpus: split; RTX 3080 (nvidia-smi 0) main, share 0.50; RTX 3060 (nvidia-smi 1) split, share 0.50 (free VRAM)
           gpus: RTX 3080 layers 0-18, 4864 experts (8.0 GiB); RTX 3060 layers 19-39, 5372 experts (8.9 GiB)
```

All three runs completed greedy chat generations (`17 + 25` answers `42`; a 90-token description of basalt). Peer and split also read a 3,505-token prompt and summarised it correctly. These are single-run smoke numbers, not a benchmark: an 80 to 90 token reply decoded at 117.0 tok/s (one card), 119.9 (peer) and 119.5 (split); the 3,505-token prompt was read at 1,404 tok/s (peer) and 1,862 tok/s (split). Output text can differ between modes by near-ties, because an expert computed on the CPU rounds differently from one computed on a GPU.

**Which pack.** This fork reads `.basalt` files that carry an `hc8` section. The *current* public `jesdga/Qwen4-35B-A3B-Basalt` file (Basalt 0.7.0+, with `dense_i8`, `head_i8` and `hc_fp8` sections) fails at load with `lacks the dense, dense.index, experts, experts.layout or hc8 section`. The file at that repository's revision `48ac27498e` (2026-12-04, 45.4 GB) loads and was used for the runs above.

## Origin and license

Independently maintained by [Nevern1y](https://github.com/Nevern1y). Based on [BasaltFit-Ampere v0.1.0](https://github.com/migk153/BasaltFit-Ampere/tree/24c93d645bda8424a81d4783cd6bd27a9692b0e2), derived from [Basalt-RTX40](https://github.com/FahadAlAlawi/basalt-RTX40) and [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo. Thanks to the upstream contributors and the [Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) community. This is not an official upstream release.

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_LICENSES) · [NVIDIA CUDA terms](https://docs.nvidia.com/cuda/eula/index.html). Model weights have separate licenses.
