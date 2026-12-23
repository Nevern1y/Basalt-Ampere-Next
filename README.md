<p align="center">
  <img src="assets/ampere-next.png" width="100%" alt="Basalt Ampere Next — local inference on Windows and Linux for Basalt, GGUF and Safetensors">
</p>

<p align="center">
  <strong>One local dashboard. Three model formats. One OpenAI-compatible endpoint.</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="docs/compatibility.md">Compatibility</a> &nbsp; · &nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp; · &nbsp;
  <a href="#build-from-source">Build</a> &nbsp; · &nbsp;
  <a href="https://github.com/Nevern1y/Basalt-Ampere-Next/issues/new?template=hardware.yml">Report your GPU</a>
</p>

## Download · [v0.2.0-rc1](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/tag/v0.2.0-rc1)

| Platform | Native CUDA target | Portable package | Checksum |
| :--- | :--- | :--- | :--- |
| **Windows x64** | SM 86 · 89 | [**Download ZIP**](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/download/v0.2.0-rc1/Basalt-Ampere-Next-v0.2.0-rc1-windows-x64.zip) · 561 MiB | [SHA-256](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/download/v0.2.0-rc1/Basalt-Ampere-Next-v0.2.0-rc1-windows-x64.zip.sha256) |
| **Linux x64** | SM 86 | [**Download ZIP**](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/download/v0.2.0-rc1/Basalt-Ampere-Next-v0.2.0-rc1-linux-x64.zip) · 104 MiB | [SHA-256](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/download/v0.2.0-rc1/Basalt-Ampere-Next-v0.2.0-rc1-linux-x64.zip.sha256) |

Use **Python 3.12 x64** and extract into a new folder. Weights and optional runtimes are separate. [Previous stable release](https://github.com/Nevern1y/Basalt-Ampere-Next/releases/tag/v0.1.0) · [Hardware requirements](docs/platforms.md)

## Quick start

From the extracted folder, open the model library to browse Hugging Face, check memory requirements and try a prompt. Add `--library "my models"` to include a local folder.

```sh
python launch.py --allow-downloads
```

**[Open the dashboard](http://127.0.0.1:19940/library)** &nbsp; · &nbsp; API base URL: `http://127.0.0.1:19940/v1`

| Format | Runtime | Setup | Tested models |
| :--- | :--- | :--- | :--- |
| **Basalt** | Native CUDA | Included | Swift Q4 · Qwen4 NVFP4 · Inkling 2 Mini |
| **GGUF** | llama.cpp | `python launch.py --install llama` | SmolLM2 Instruct |
| **Safetensors** | Transformers CPU | `python launch.py --install transformers` | Pythia-14m |

Install optional runtimes before starting the server. Once installed, local models work offline. Omit `--allow-downloads` to disable Hub access.

<details>
<summary><strong>Try a small chat model on CPU</strong> · GGUF, 105 MB</summary>

Use CPython 3.12 x64. Extract a portable package in a new writable directory, or install the launcher dependencies from source with `python -m pip install -r requirements-windows.txt` in a clean 3.12 environment (Windows or Linux x64). You don't need CUDA, a native build or a Hugging Face account for this CPU example. On Windows use `py -3.12` instead of `python` if needed.

```sh
python launch.py --install llama
python launch.py --repo bartowski/SmolLM2-135M-Instruct-GGUF --revision 09816acd5d99df7be770d85ea30822623dab342c --artifact SmolLM2-135M-Instruct-Q4_K_M.gguf
python launch.py --repo bartowski/SmolLM2-135M-Instruct-GGUF --revision 09816acd5d99df7be770d85ea30822623dab342c --artifact SmolLM2-135M-Instruct-Q4_K_M.gguf --download
python launch.py --model models/6bdf22c25143d3b495adf0c37450324c --gpu cpu --alias local --plan --json
python launch.py --model models/6bdf22c25143d3b495adf0c37450324c --gpu cpu --alias local --library models
```

The first Hub command lists sizes, hashes and license. The second downloads **only** that variant (105,454,432 bytes, Apache-2.0 as reported by the Hub) and prints `local`, the verified snapshot path. To resume after Ctrl+C, repeat it with the same commit. Installation and download require a connection; serving a local model does not. Use `--examples` to list pinned examples offline.

Open [Models](http://127.0.0.1:19940/library) to check, register and try a model. Point a client at **`http://127.0.0.1:19940/v1`**, model **`local`**. The first generation loads the model. Stop with Ctrl+C. In another terminal:

```sh
python tools/check_local.py --tokens 48
curl http://127.0.0.1:19940/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"local","messages":[{"role":"user","content":"Name an ocean bordering Peru."}],"temperature":0,"max_tokens":48}'
```

</details>

<details>
<summary><strong>Use your own weights</strong> · GGUF, Safetensors and split files</summary>

```sh
python launch.py --model "my models" --artifact example.gguf --gpu 0 --plan --json
python launch.py --model "my models/example.gguf" --alias local
python launch.py --install transformers
python launch.py --model "my models/checkpoint" --gpu cpu --alias local
```

Select the first shard of a split GGUF. For Safetensors keep the config, fast tokenizer, all shards and their index together. Use the index to disambiguate variants. `--inspect` checks registration while unloaded; `--plan` does not start a serving worker. `--backend auto` uses the container and installed implementation; `--backend basalt|llama|transformers` is binding. Invalid headers, unsupported options and memory failures are not reasons to silently switch backends. Without a chat template use `/v1/completions` with `prompt`, not `messages`.

A second small example is the **base model** Pythia-14m (Apache-2.0, not an instruction model):

```sh
python launch.py --repo EleutherAI/pythia-14m --revision cf967c0a9a04383db6f7b1108d86b2962634b4ac --artifact model.safetensors --download
python launch.py --model models/efbd927809d4db2f825cc389a748ed02 --alias local --gpu cpu
curl http://127.0.0.1:19940/v1/completions -H 'Content-Type: application/json' -d '{"model":"local","prompt":"The Pacific Ocean is","temperature":0,"max_tokens":16}'
```

`python launch.py --library models --allow-downloads` starts the picker without a model. The dashboard can select artifacts in the specified folders and their immediate subdirectories. Hub operations are opt-in, restricted to Hugging Face and require explicit selection. For a gated repository accept its terms first and set `HF_TOKEN` outside the command line. Never share `state/`, private paths, keys or logs. The server listens only on loopback; do not expose it through a proxy.

</details>

<details>
<summary><strong>Run a native Basalt pack</strong> · NVIDIA, expert placement and multi-GPU</summary>

Use the matching native binary and an NVIDIA driver for its CUDA runtime. Windows requires the VC++ x64 runtime. No optional backend is needed. The original command remains:

```bat
Start-Basalt-Next.cmd --model "D:\Models\Swift.basalt" --alias local --scenario agent
```

On Linux use `sh Start-Basalt-Next.sh --model /models/model.basalt --alias local`. See the [native dashboard](http://127.0.0.1:19940/native), `/health`, `/v1/status` and `/v1/models`. Registering a model is not proof of generation. A v2 launcher config accepts the same model settings: `python launch.py --config config.json --entry local --plan --json`. For server-specific options and native multi-model serving, continue to use `bin/basalt serve --config config.json`.

```sh
python launch.py --model model.basalt --gpu 0 --spec 0 --max-context 8192 --plan --json
python launch.py --model model.basalt --gpu 1,0 --gpu-mode peer --gpu-share 3,1 --plan --json
python launch.py --model model.basalt --gpu all --gpu-mode split --plan --json
```

The first physical index is primary. Respect `CUDA_VISIBLE_DEVICES`; choose only visible, compiled architectures. Remove `--plan --json` to serve. Shares are relative, not GiB. Check each card's budget, not the sum. The loader decides final placement. See [GPU modes](docs/configuration/gpus.md), [error codes and release checks](docs/compatibility.md).

</details>

## Native engine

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

**Swift Q4 · RTX 3080 10 GB · Windows 11** — native server, 16K context, fixed expert placement. Two runs per version in ABBA order.

| Metric | v0.1.0 | v0.2.0-rc1 |
| :--- | ---: | ---: |
| Decode · accepted tokens/s | 50.00 | **49.54** |
| Time to first token · ms | 703 | **680** |
| Startup including load · s | 16.84 | **16.81** |
| Peak device memory · MiB | 8,176 | **8,073** |

The small sample does not establish a general speedup. [Run conditions, ranges and quality checks](docs/compatibility.md#controlled-native-comparison)

<details>
<summary><strong>Earlier benchmarks</strong> · v0.1.0 workload breakdown</summary>

Historical v0.1.0 measurements only. These are **not** results for the new launcher or other model families.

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

</details>

### Run it on your GPU

With the server running as `local`, open a second terminal in the same folder:

```bat
py -3.12 benchmark.py
```

Add `--suite code` or `--suite long` for the other workloads. For comparable runs restart the server between suites. The client sends synthetic prompts to loopback only and prints timings, not generated text. It never executes a tool call or uploads results.

**Using an RTX 3050, 3060, 3070, 3080 Ti or 3090?** [Share a hardware report](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/new?template=hardware.yml). Failed loads are useful too. Include the pack variant, VRAM, CPU, RAM and driver. Keep private prompts, keys and `state/` out of reports.

## Build from source

<details>
<summary><strong>Windows x64</strong> · Visual Studio 2022 and CUDA 13.5</summary>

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

The Windows script defaults to `BASALT_MODELS=all`, `86;89`, two workers and the validation targets. Set `BASALT_BUILD_DIR` and `BASALT_BIN_DIR` to separate staging paths to protect an existing installation. For converter tests also install `safetensors==0.8.0 pyyaml==6.0.3 tqdm==4.70.1`. This is a source build, not an archive upgrade.

</details>

<details>
<summary><strong>Linux x64</strong> · GCC 13 and CUDA 13</summary>

On Linux x64 use GCC 13, CUDA 13, CMake 3.24+, Ninja and Python 3.12:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-test.txt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=ON -DWERROR=ON
cmake --build build -j2 --target basalt basalt-vision basalt-validation
ctest --test-dir build -L cpu --output-on-failure
bin/basalt --capabilities
```

Use `-DBASALT_MODELS=qwen4exp` for a selective build or `'-DCMAKE_CUDA_ARCHITECTURES=86;89'` for both targets. See [build checks](docs/building.md) and [packaging](docs/compatibility.md#packaging).

</details>

## Origin and license

Thanks to [Clayton (@sacgsxr), PR #1](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/1) for the Linux CUDA 13 fix, Ampere parity and GPU selection cases, config migration, executable scripts, documentation and the 3080 + 3060 community report. No second-GPU speedup is implied.

Independently maintained by [Nevern1y](https://github.com/Nevern1y). Based on [BasaltFit-Ampere v0.1.0](https://github.com/migk153/BasaltFit-Ampere/tree/24c93d645bda8424a81d4783cd6bd27a9692b0e2), derived from [Basalt-RTX40](https://github.com/FahadAlAlawi/basalt-RTX40) and [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo. Thanks to the upstream contributors and the [Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) community. This is not an official upstream release.

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_LICENSES) · [NVIDIA CUDA terms](https://docs.nvidia.com/cuda/eula/index.html). Model weights have separate licenses.
