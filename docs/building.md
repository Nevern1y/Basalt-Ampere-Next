# Building and testing

See the [README](../README.md) for installation and [platforms](platforms.md) for Windows build options.

The Linux runtime fix, Ampere regression cases, two-card observations and GPU documentation come from
[Clayton (@sacgsxr), PR #1](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/1), head `1e9ac43`.
The reported 283 tests (8 skipped, 0 failed) used only `qwen4exp` on Ubuntu 24.04, GCC 13.3, nvcc 13.0.88,
RTX 3080 + RTX 3060. This was not an Ada, Windows, all-model or warnings-as-errors run.

## What is in the repository

- `src/`, `include/`: the engine (`basalt`, `basalt-bench`, `basalt-probe`, `basalt-vision`).
- `serve/`: the Python server with the OpenAI and Anthropic API and the stats page.
- `tools/`: the converter (`tools/convert/convert.py`), the `.basalt` reader (`model_file.py`), the quality suite (`quality_suite/`), the wikitext KLD gate (`ppl_gate.py`), the
  greedy-identity check and the tokenizer.
- `tests/`: parity and unit tests. `data/`: expert profiles (`data/profiles`) and benchmark fixtures (`data/bench`).

The build fetches nothing. The ggml and llama.cpp parts Basalt uses (quantization formats, CPU dot products, MMQ) are in `src/` and
`include/basalt/ggml/`, under the MIT licence in `THIRD_PARTY_LICENSES`.

`-DWERROR=ON` makes project warnings errors (CI sets it on Linux).

The CUDA files are the cost: the largest (`src/models/qwen4exp/kernels/dec_moe*.cu`) take several minutes each and about 6 GiB of RAM in
`ptxas`, so build with `-j1` or `-j2` on a small machine and give the build at least 6 GiB. Memory-limited builds (a cgroup, a container)
throttle `ptxas` to a crawl rather than failing.

## Building only some models

`-DBASALT_MODELS=<ids>` is a semicolon list of architecture ids, or `all`, which builds every model, including any added later. The option is required: a configure that leaves it out stops and says so. A model left out is not compiled at
all: its C++ and CUDA sources, its kernels and its tests are skipped, which is most of the build time for DeepSeek.

| Model | Id |
| --- | --- |
| Qwen3.8-Flash-Next | `qwen4exp` |
| DeepSeek-V4.1-Flash | `deepseek41` |
| Qwen3.8-27B | `qwen35` |
| Qwen3.6-35B-A3B | `qwen35moe` |
| Hy4-flash | `hy4flash` |
| Inkling 2 Mini | `inkling2` |
| Muse Glimmer 1.5 30B | `museglimmer` |
| ERNIE-5.5-Flash | `ernie55` |
| Gemma 4 | `gemma4` |
| GLM-5.3-Flash | `glm5next` |

```sh
cmake -S . -B build -DBASALT_MODELS=qwen4exp                  # Flash-Next only
cmake -S . -B build -DBASALT_MODELS=deepseek41                # DeepSeek only
cmake -S . -B build -DBASALT_MODELS=qwen35                    # the 27B only
cmake -S . -B build -DBASALT_MODELS=hy4flash                  # Hy4-flash only
cmake -S . -B build -DBASALT_MODELS=inkling2                  # Inkling 2 Mini only
cmake -S . -B build -DBASALT_MODELS=ernie55                   # ERNIE-5.5-Flash only
cmake -S . -B build "-DBASALT_MODELS=qwen4exp;deepseek41"     # a list; quote the semicolon
```

An unknown id, an empty value or no value stops the configure and names the valid ids. A pack of a model the build left out fails at load with
`architecture is 'deepseek41', a Basalt model this build left out (built with BASALT_MODELS=qwen4exp); rebuild with cmake
-DBASALT_MODELS="qwen4exp;deepseek41;qwen35" to load it`. The value is kept in the build folder's cache: to change it, pass the option again (`-DBASALT_MODELS=all` goes back to every
model).

## Tests

Use a separate build and bin directory per toolkit and architecture. A build of only the `basalt` target does not create the tests.
For example, from a Linux checkout with GCC 13, a Python 3.12 test environment and the CUDA toolkit on PATH:

```sh
set -e
export CUDACXX=/usr/local/cuda-13.0/bin/nvcc
export PATH="$(dirname "$CUDACXX"):$PATH"
b="$PWD/build-13.0-dual"
cmake -S . -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DWERROR=ON \
  -DBASALT_MODELS=all '-DCMAKE_CUDA_ARCHITECTURES=86;89' "-DBASALT_BIN_DIR=$b/stage/bin"
cmake --build "$b" -j2 --target basalt basalt-vision basalt-validation
ctest --test-dir "$b" -L cpu --output-on-failure
for devices in 0,1 1,0; do
  CUDA_VISIBLE_DEVICES="$devices" ctest --test-dir "$b" -V -j1 \
    -R '^(peer_share_parity|gdn_head_split_parity|cvec_parity|gqa_attn_parity)$'
done
cuobjdump --list-elf "$b/stage/bin/basalt" | grep -E 'sm_(86|89)' | sort -u
```

Repeat in fresh directories with `86` or `89` and matching cards, and CUDA 12.8 or 12.9 to exercise the earlier CUDA graph API.
`basalt-validation` builds the CPU executables and the applicable GPU smoke programs. Use an unqualified build to prepare
all other GPU tests. With Ninja, `-DBASALT_LOW_MEMORY_BUILD=ON` builds the Qwen expert kernels one translation unit
at a time, without changing CUDA optimization. For other generators or a whole-build limit, use `cmake --build "$b" --parallel 1`.
Neither setting reduces the memory needed for one compiler process or for inference. Do not add `--Ofast-compile=max`:
with CUDA 13.0 on SM86 this changed expert output bits and made the peer kernel much slower. Reconfigure and rebuild
older low-memory builds, then run `ctest --test-dir "$b" -R '^dec_moe_peer_rings$' -V --no-tests=error` on one GPU.

The plain CMake default is `86`. Single-architecture builds reject a main or peer card not compiled in. Check the generated
nvcc commands for each target, not just the executable's list of images. For a smaller build use `-DBASALT_MODELS=qwen4exp`.
Set `CUDA_VISIBLE_DEVICES` to the intended cards before other GPU tests, since some inspect every visible device.
With one compatible card the parity programs still check single-device arithmetic. A `SKIP: two-GPU` line in verbose output
means no second-device result, even if the executable passed. Report the selected device ordinals, compiler and driver versions,
max errors, hashes, failures and skips, not local paths, weights or prompts.

`gqa_attn_parity` checks the frozen FP16 and int8 caches against a separate double-precision CPU softmax on ordinary,
device-position and segmented launches. The absolute limit for these doubled-scale queries is 0.005 (about five FP16
steps at magnitude one, including rounding queries, probabilities and cache cells); normal-scale decode keeps 0.001.
The bitwise checks are separate: a numerical pass is not permission to replace a mismatched sm_86 or sm_89 hash.

- Kernel parity tests need the GPU. `expert_parity` and `pool_test` use a synthetic fixture; `--file experts.bin` checks real blobs.
- Server tests: `python -m unittest discover -s serve/tests -t .` after `pip install -r requirements-test.txt`.
- Tokenizer parity: register `tokenizer_parity` with `-DBASALT_TOKENIZER_DIR=<a pack's tokenizer/ directory>`.

A tail over-read is a read past the last byte a tensor owns, and the driver hands out device memory in slabs, so a plain
`compute-sanitizer --tool memcheck` misses one that lands in a neighbouring allocation's bytes. `tools/run_sanitizer.sh`
runs a parity test under `--tool memcheck --padding 65536`, which puts a guard band after every allocation, and first
runs two controls that plant an over-read and must fault: without them a green run proves nothing. The sanitizer returns
the target's own exit status, so the gate reads the error count the sanitizer prints as well: a target that trips an
over-read and still exits 0 is not a pass.

`basalt-bench` reads its prompts from `data/bench` (run from the repository root, or pass `--fixtures DIR`).
