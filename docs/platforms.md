# Platforms

Linux x64 and Windows x64 with NVIDIA Ampere (`sm_86`, RTX 30-series) and Ada (`sm_89`, RTX 40-series) cards: this fork's supported
capabilities. The Windows release is the tested one; Linux x64 builds from source ([README](../README.md#linux)) and was
verified on an RTX 3080 12 GB plus an RTX 3060 12 GB ([two cards](configuration/gpus.md#two-rtx-30-cards)). CI builds all but Windows on
Arm and runs the CPU tests on each. The GPU tests and the quality suite need a card.

This fork's build line is Ampere and Ada: every path runs on `sm_86` or `sm_89` as the only card, the main card or a second card, and
every other architecture is refused at start and at configure ([GPUs](configuration/gpus.md)). Blackwell cards (sm_120, sm_121)
are served by upstream, which covers them better. The Arm64 CPU build stays (NEON kernels, a discrete Ampere or Ada card).

| | Linux | Windows | Linux Arm64 |
| --- | --- | --- | --- |
| OS | x86-64, AVX2 (AVX-512 used when present) | Windows 10 1903+ x64 | Armv8.2 with the dot product, a discrete sm_86 or sm_89 GPU |
| Compiler, build | GCC 13+, CMake 3.24+ | MSVC 19.44 (VS 2022), CMake 3.24+, Ninja | GCC 13+, CMake 3.24+ |
| CUDA, Python | 12.8+ (13.0 tested), 3.12+ | 13, 3.12+ | 13, 3.12+ |

## Release archives

Each release carries `basalt-vX.Y.Z-linux-x64.tar.gz`, `basalt-vX.Y.Z-linux-arm64.tar.gz` (Ada builds on Arm hosts) and
`basalt-vX.Y.Z-windows-x64.zip`: `bin/` (`basalt`, `basalt-bench`,
`basalt-probe`, `basalt-vision`), `serve/`, `tools/` (what the server imports), `data/`, `docs/`, `requirements.txt` and the licences.
They hold no CUDA libraries and no Python environment. Needs:

- An NVIDIA driver of the R580 branch or newer. The archives are built with CUDA 13.0.2, whose Linux minimum is 580.95.05; NVIDIA
  publishes no Windows minimum since 13.0, so use a current driver there.
  On Linux, 615 builds before 615.71.09 make every reply loop endlessly: if output loops or looks garbled,
  update the driver before anything else.
- The CUDA 13 runtime libraries (cudart, cuBLAS) on the library path (`PATH` on Windows).
- glibc 2.38 and a libstdc++ that provides `GLIBCXX_3.4.32` (GCC 13's), on the Linux archives. Both are built on
  Ubuntu 24.04, so they will not start on Ubuntu 22.04 (glibc 2.35) and fail with
  `version 'GLIBC_2.38' not found` and `version 'GLIBCXX_3.4.32' not found`. Build from source on such a host, or use a
  container image; there is no older-baseline archive. A source build on Ubuntu 22.04 needs GCC 13+ and CMake 3.24+,
  which that release does not ship (it has GCC 11.4 and CMake 3.22), so the toolchain has to be raised first.
- Python 3.12+ with the requirements in a `.venv` at the archive's top directory, which `bin/basalt serve` uses when it is there:

```sh
cd basalt-vX.Y.Z-linux-x64                   # tar xzf the archive first; on Windows unzip it
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

On Windows: `py -3.12 -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt`. Then follow the README's quick start from the
model download on: `bin/basalt serve --config basalt_config.json`. `bin/basalt-bench` starts the `basalt` beside it and
reads the archive's `data/bench`.

## Container image

`Dockerfile` builds the engine, the server and the server's venv into one image on a CUDA 13 base: the release archive's tree,
with the venv already installed. Building it needs no GPU.

```sh
docker build -t basalt .
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all \
    -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models" -p 8080:8080 basalt
```

`/data` holds `basalt_config.json` (v2; `tools/migrations/config_v1_to_v2.py` converts an older file) and takes the server's
folder per model under `~/.cache/basalt`, where `HOME` points: its engine log and, when the conversation disk tier is on, that
tier. A pack is read where it lies, so the packs go on `/models` and the config names them by their mount path
(`/models/<pack>.basalt`); paths in the config are relative to the config file. The entrypoint is
`basalt serve --config /data/basalt_config.json --host 0.0.0.0` and arguments after the image name follow it (`--api-key KEY`).
The served port is `server.port` (8080) and the mapped host port has to match it; `--gpu` names the cards the container sees.

Benchmark and quality numbers describe native runs, not the container.

## Platform code

OS code lives only behind the platform layer: [platform code](architecture/platform-code.md).

## FFmpeg for video

Video input loads FFmpeg's shared libraries at run time (libavformat, libavcodec, libavutil and libswscale of release 6, 7, 8 or 9; nothing
is linked or shipped). Linux: the distribution's runtime packages (`libavformat62` and its siblings on Ubuntu 26.04, `libavformat60`
on 24.04), found by the system loader. Windows: a shared FFmpeg build (`avformat-62.dll` for 8, `avformat-63.dll` for 9, and the rest, from gyan.dev or BtbN) beside
`basalt.exe` or in a `PATH` directory; the current directory is never searched. Without them video is off and the server says why.
GPU decoding needs an FFmpeg build with NVDEC (the distribution packages and the gyan.dev and BtbN builds have it); without it
frames decode on the CPU.

## Windows limitations

- Portable host registrations stay within the visible adapters' DXGI non-local allowances, leaving driver headroom.
  Whole-expert slices retain their own device aliases; the unregistered tail is locked in the working set.
  Qwen and DeepSeek's resident RAM tiers share CUDA host VMM when supported, with ordinary registration as the fallback.
  Allocation-backed pins stay in RAM across SLEEP/WAKE; the expert caches can still return their VRAM.
- Large pages need "Lock pages in memory" (Administrators). Without it the engine uses 4 KiB pages and says so at start.
- No shared arena files and no cgroup limits. `--ple-io direct` reads through the file cache.
- `basalt serve` runs the Python server as a child.
- A display-attached GPU can hit the driver's timeout (TDR). Raise `TdrDelay` under `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers`.
- A card that drives the desktop has VRAM that moves between starts, so greedy output can differ run to run. Pin `expert-cache` and raise
  `vram-reserve-mib` for reproducible output.
- Quality is not measured on Windows, and there are no headline benchmark numbers for it. Report Windows problems as issues labelled `windows`.

## Building on Windows

From a Developer command prompt (or after `vcvarsall.bat x64`):

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DBASALT_MODELS=all
cmake --build build -j
ctest --test-dir build -L cpu -j 8 --output-on-failure
```

The executables land in `bin/` whatever the generator is (a Visual Studio generator would otherwise put them in `bin/Release`, away from `data/`).

`-DBASALT_MODELS` is required here as everywhere: `all`, or the ids of the models you want ([building](building.md#building-only-some-models)).

If tests fail to create fixtures, point `TEMP` and `TMP` into the build tree. CUDA 13.2+ headers need `/Zc:preprocessor`; the CMakeLists
passes it to nvcc's host compiler.

## Numerics across the two builds

The CPU expert kernel is compiled by MSVC on Windows and GCC on Linux. On one commit, `expert_parity` and `pool_test` give 0 failures
on both, and the pool output matches the serial run bit for bit.

Greedy tokens can differ across the builds. One build matches itself run to run, so the difference is the host compiler's CPU expert code. With tiers pinned and adaptive swaps off, `struct` matches over 300 tokens, `conv` diverges at
token 23 and `prose` at 44 (this fork's runs). The Windows build's quality ([quality](precision/quality-suite.md)): `basalt-bench --quality 100 -- --kv int8` against a base built
under MSVC (same llama.cpp commit and BF16 GGUF; PPL 3.2771, 3.2759 on the scored rows, against the reference's 3.2749 and
3.2733), `Qwen3.8-FN-NVFP4` (122.6 GiB), RTX 4090 at 450 W: PPL 3.3119, KLD 0.0619, same top-1 91.79%. The card's
NVFP4-DQ6_K (122.0 GiB), RTX 5090 at 400 W + RTX 5060 Ti at 180 W: 3.304, 0.0624, 91.65%. GPU, base and pack file differ
as well as the compiler, so this does not isolate the compiler.
