# Platforms

Linux x64 and Windows x64 with NVIDIA Ampere (`sm_86`, RTX 30-series) as the primary locally verified architecture; Ada (`sm_89`, RTX 40-series) is compiled into dual-target builds (`86;89`) and accepted at runtime when compiled in, but untested locally on physical hardware. [Clayton (@sacgsxr), PR #1](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/1) reported Linux
x64 generation with an RTX 3080 12 GB and an RTX 3060 12 GB ([two cards](configuration/gpus.md#two-rtx-30-cards)).
The GPU tests and the quality suite need a card.

A dual-target build accepts `sm_86` or `sm_89` as the only card, the main card or a second card, and
every other architecture is refused at start and at configure ([GPUs](configuration/gpus.md)). Blackwell cards (sm_120, sm_121)
are served by upstream, which covers them better. The Arm64 CPU build stays (NEON kernels, a discrete Ampere or Ada card).

| | Linux | Windows | Linux Arm64 |
| --- | --- | --- | --- |
| OS | x86-64, AVX2 (AVX-512 used when present) | Windows 10 1903+ x64 | Armv8.2 with the dot product, a discrete sm_86 or sm_89 GPU |
| Compiler, build | GCC 13+, CMake 3.24+ | MSVC 19.44 (VS 2022), CMake 3.24+, Ninja | GCC 13+, CMake 3.24+ |
| CUDA, Python | 12.8+ (13.0 tested), 3.12+ | 13, 3.12+ | 13, 3.12+ |

## Release archives

Use the archive matching your OS and read `manifest.json` and `capabilities.json` inside. The portable packages built by
`tools/package_local.py` require CPython 3.12 x64, include the server dependencies and never contain weights. Windows bundles
redistributable CUDA 13 libraries; Linux needs the matching CUDA runtime and cuBLAS on the dynamic library path for native inference.
The Linux target is Ubuntu 24.04 x64. A WSL2 build is not proof of bare-metal operation. ARM and other Linux distributions are
source targets, not tested portable packages. See [compatibility and acceptance commands](compatibility.md).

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
- Results on Windows depend on available desktop VRAM; use the same settings and weights when comparing versions.
- The native adapters share a DXGI local VRAM budget. The engine also reserves host RAM for the desktop. A growing context or an image can reclaim GPU space used for cached weights.

## Building on Windows

From a Developer command prompt (or after `vcvarsall.bat x64`):

```bat
set "BASALT_BUILD_DIR=%CD%\build-dual"
set "BASALT_BIN_DIR=%BASALT_BUILD_DIR%\stage\bin"
set "CMAKE_CUDA_ARCHITECTURES=86;89"
set "CMAKE_BUILD_PARALLEL_LEVEL=2"
set "BASALT_MODELS=all"
call Build-Windows.cmd
ctest --test-dir "%BASALT_BUILD_DIR%" -L cpu --output-on-failure
```

By default the script builds all adapters, both architectures, CPU tests and selected GPU parity targets. Set `BUILD_TESTING=OFF` to omit tests,
`WERROR=ON` to promote warnings or `CMAKE_CUDA_ARCHITECTURES=86` for Ampere alone. Use the two directory settings together
to avoid replacing a working installation. Staged programs still need the distribution's `data/` and server files beside `bin/`.
Set `CUDA_PATH` before the build and keep its runtime DLL directories on PATH while running tests. No manual CUDA version define is needed.

For a faster development build, use a separate directory, select just the models and GPU you need and omit the tests. For example, on Ampere:

```bat
set "BASALT_BUILD_DIR=%CD%\build-ampere"
set "BASALT_BIN_DIR=%BASALT_BUILD_DIR%\stage\bin"
set "CMAKE_CUDA_ARCHITECTURES=86"
set "BASALT_MODELS=qwen4exp;museglimmer"
set "BUILD_TESTING=OFF"
call Build-Windows.cmd
```

For subsequent engine edits in the same developer prompt, run `cmake --build "%BASALT_BUILD_DIR%" --target basalt --parallel 2`. Keep the Ninja build directory. Switching CUDA targets or compilers in it can force an expensive rebuild. A version-only change recompiles just the sources that report the version and relinks their dependents. The first build after upgrading from beta.2 also removes the old global C++ version flag, so expect a one-time C++ rebuild.

`-DBASALT_MODELS` is required here as everywhere: `all`, or the ids of the models you want ([building](building.md#building-only-some-models)).

If tests fail to create fixtures, point `TEMP` and `TMP` into the build tree. CUDA 13.2+ headers need `/Zc:preprocessor`; the CMakeLists
passes it to nvcc's host compiler.

## Historical upstream numerics (not measured for this release)

The CPU expert kernel is compiled by MSVC on Windows and GCC on Linux. On one commit, `expert_parity` and `pool_test` give 0 failures
on both, and the pool output matches the serial run bit for bit.

Greedy tokens can differ across the builds. One build matches itself run to run, so the difference is the host compiler's CPU expert code. With tiers pinned and adaptive swaps off, `struct` matches over 300 tokens, `conv` diverges at
token 23 and `prose` at 44 (this fork's runs). The Windows build's quality ([quality](precision/quality-suite.md)): `basalt-bench --quality 100 -- --kv int8` against a base built
under MSVC (same llama.cpp commit and BF16 GGUF; PPL 3.2771, 3.2759 on the scored rows, against the reference's 3.2749 and
3.2733), `Qwen3.8-FN-NVFP4` (122.6 GiB), RTX 4090 at 450 W: PPL 3.3119, KLD 0.0619, same top-1 91.79%. The card's
NVFP4-DQ6_K (122.0 GiB), RTX 5090 at 400 W + RTX 5060 Ti at 180 W: 3.304, 0.0624, 91.65%. GPU, base and pack file differ
as well as the compiler, so this does not isolate the compiler.
