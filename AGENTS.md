# AGENTS.md

Basalt-Ampere is the community NVIDIA Ampere (`sm_86`) fork of [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) (`v0.10.0-ada.2`), itself a fork of upstream [Basalt](https://github.com/jesdga95/basalt) (Blackwell). A model runs on one GPU, optionally with more GPUs as peer expert tiers, and, for the mixture-of-experts models, system RAM holding the rest (a dense model runs fully on one GPU). The C++20/CUDA engine is in `src/` and `include/`, each model's own code under `src/models/<model>`, and the Python server with an OpenAI- and Anthropic-compatible API is in `serve/`.

## This fork vs. the prose it inherited

- **`ampere-sm86` is the default branch and builds `sm_86` as its primary architecture; `main` tracks upstream Basalt-Ada (`sm_89`).** Branch from and open PRs against `ampere-sm86`.
- `CONTRIBUTING.md` still describes upstream Basalt-Ada's target: every main-GPU rule in it is written for `sm_89`. In this fork the same rules apply to **`sm_86`**. The executable truth is `cmake/target_arch.cmake`: exactly one compute capability per build, one of `86`, `89`, `120`, `121`, passed to the sources as `BASALT_CUDA_CC`. Below 90 the arch takes no `a` suffix (`86-real`).
- **Leaving out `-DCMAKE_CUDA_ARCHITECTURES=86` silently builds `sm_120`**, and the engine then refuses the Ampere card as its main GPU (`src/program/gpu_select.cpp`). The `Dockerfile` now defaults to `sm_86`, so `docker build` is the Ampere path.
- `.coderabbit.yaml` likewise still calls `sm_89` primary — apply its path instructions to `sm_86` — and auto-reviews PRs into `main` only.

## Rules that bite on pre-sm_90

- No FP8 tensor cores, no `cvt.rn.f16x2.e4m3x2` (sm_89+), no TMA (`cp.async.bulk*`), no thread-block clusters, no `mul.rn.bf16x2`, no block-scaled FP4 MMA. Guard those with `#if BASALT_CUDA_CC >= 89` / `>= 90` and give shared device headers a software fallback — see `include/basalt/kernels/narrow_bf16.cuh` and the `< 89` branch of `src/models/qwen4exp/kernels/hc_fp8_mix.cu`.
- Never spell the capability in C++; read `include/basalt/core/cuda_cc.hpp`. A test that needs an sm_90+ feature must `return 77` (ctest skip), never fail.
- NVFP4 (`fp4_dense`, `moe_fp4`) does work on `sm_86`, through FP16 `mma.sync` rather than hardware FP4. Converting FP32 activations to FP16 before MMA must handle `> 65504` (NaN) and `< 6e-8` (underflow) and apply the per-row scale consistently; both were real bugs here.
- Not every FP8 or FP4 path needs a software fallback either: dense MXFP8 and BF16 rows run on the ordinary `mma.m16n8k16` f16/bf16 products (sm_80+) from exact operands, not on a block-scaled MMA kind. Read what a kernel actually asks of the hardware before writing a fallback for it.
- A card of another capability is usable only as a peer expert tier, and only in a build with `-DPEER_AMPERE=ON` or `-DPEER_ADA=ON`: off by default, and never allowed to change the primary fast path.

## Packs: the file format version is coupled to the engine

- A `.basalt` header is 64 KiB: the magic `BASALTMF` then a `u32` version (`include/basalt/core/model_format.hpp`). The engine reads the versions that header names and refuses a newer file by name, so **the format version is coupled to the engine version**: published packs track it (`DeepSeek-V4.1-Flash-1017-*` are v2, one file; `-1214-*` are v3, written in parts — both read here, the parts reader is in the base since the v0.10.0 sync).
- Read any pack's version without downloading it: `curl -sL -r 0-15 <the resolve URL> | xxd`. A pack's sections are in the same 64 KiB, so one range read answers "does this build know every section it holds" too.
- Card limits are per model and enforced before the load: DeepSeek-V4.1-Flash runs `peer` on up to **5** cards and `split` on **2** (`tensor` refused), and naming more cards than a mode takes is refused. `gpu-mode pool` is one single-GPU engine per card, so each card needs its own model and KV — it is not a way to spread one big model over more cards. Raising DeepSeek's peer cap was measured, not assumed: seven cards load, place every expert in VRAM and answer the same greedy text, and neither decode nor prefill gets faster (decode 89.4 against 95.9 tok/s median in one session; `basalt-bench -p 65536` 1986 ± 27 against 2121 ± 39 tok/s, the same binary on five and seven cards), because on a host without NVLink a pinned-RAM expert read costs what a remote card's does while spreading experts over more cards adds combine traffic. The cap is a measured trade-off, not an arbitrary bound.

## Build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=qwen4exp
cmake --build build -j"$(nproc)"     # bin/basalt, bin/basalt-bench, bin/basalt-probe, bin/basalt-vision
```

- `-DBASALT_MODELS` is **required** (`all`, or ids such as `qwen4exp;deepseek41`; id table in [docs/building.md](docs/building.md)). One model is the practical edit loop; `all` builds ten model families.
- Add `-DBUILD_TESTING=ON` for tests and parity programs, `-DBASALT_BUILD_BENCH=ON` for the kernel microbenchmarks (CONTRIBUTING asks for a microbench line per kernel change), `-DWERROR=ON` to make project warnings errors (upstream CI does this on Linux; this fork's `release.yml` does not). `-DBASALT_TOKENIZER_DIR=<pack>/tokenizer` registers the tokenizer-parity test.
- Keep the build's structure: nvcc compiles a `.cu` on one core, so a `.cu` stays at a minute or two alone (`nvcc --time`), variants go one per file, and `tools/check_cu_includes.sh` rejects a new `.cu` including a `.cu` outside `tools/cu_includes.allow`.
- `pip install -r requirements.txt` for the server and tools, `-r requirements-test.txt` adds the test extras. Packs come from Hugging Face through `tools/convert/convert.py`; none ship in the repo.

## Test

```sh
ctest --test-dir build                                  # needs -DBUILD_TESTING=ON
ctest --test-dir build -L cpu                           # the no-GPU subset
ctest --test-dir build -R <test_name> --output-on-failure
python -m unittest discover -s serve/tests -t .         # server tests
```

- Around 130 tests `return 77`, ctest's skip code: **a green run can mean nothing ran.** Read per-test output for `SKIP:` before claiming a pass.
- A configure that finds no `python3` with `numpy` prints `basalt tests: no python3 with numpy was found` and silently registers neither `iq_parity` nor the converter tests; `pip install -r requirements.txt` (or a `.venv`, which the probe also checks) brings them back.
- Parity tests need a GPU of the build's capability; `expert_parity` and `pool_test` use synthetic fixtures and take `--file experts.bin` for real blobs. `basalt-bench` reads its prompts from `data/bench` — run from the repo root or pass `--fixtures DIR`.
- Tail over-reads need `tools/run_sanitizer.sh <test>` (guard band plus two controls that must fault); a plain `compute-sanitizer --tool memcheck` misses them.
- Cheap gates after engine edits, no GPU: `tools/check_cu_includes.sh`, `tools/check_platform_boundary.sh`, `tools/check_stderr_logging.sh`, `tools/check_model_layering.sh`, `python3 tools/check_isa_isolation.py <build-dir>`. Their `.allow` files under `tools/` only shrink — a lowered count fails until the file is lowered too.
- Editing `docs/community/runs/**` requires `python3 tools/check_benchmarks.py --fix docs/community` (those files are pinned LF by `.gitattributes`).
- `.github/workflows/` holds only `release.yml` (linux-x64 + windows-x64 `sm_86` archives from a tag): no PR build or test workflow, so local build + `ctest -L cpu` is the whole gate.

## Upstream syncs

A merge that takes upstream's side of a file both sides changed drops the fork's change with no conflict and no failing test. Upstream measures on cards with twice the memory, so a cost that only a nearly full `sm_86` card pays goes unseen there. Before a sync branch merges into `ampere-sm86`:

- **Audit the merge.** `python3 tools/sync_audit.py <fork tip before the sync> <upstream revision> <sync branch>` lists every code file where lines the fork had added are gone (`--show PATH` prints them). Read each listed file and answer it in the sync PR: upstream carries the change, the change is restored, or it is dropped on purpose and why. An unanswered file blocks the merge. An empty list proves nothing: the audit compares only files both sides changed and skips comments, short lines and documents, and it cannot see code the fork relies on that upstream removed from what both sides started with, so the bench and the tests below still apply. A long list proves little too: where upstream split a file, the lines that moved count as lost until someone reads them.
- **Bench the previous release against the sync branch** on an `sm_86` card, ABBA in one session: decode, and a 16K prompt read on a pack that leaves the card room and on one that nearly fills it. A drop beyond the run-to-run spread is an odd number: report it with its cause before the merge, not after the release.
- **Run the tests locally**, `ctest --test-dir build` on the card and `-L cpu`: no PR workflow builds.
- **Pin what the fork adds.** A fork-only change of behaviour lands with a test that fails, or no longer compiles, once the change is gone. The audit shows a lost line; only a test shows a lost behaviour.
- **Offer upstream what is not Ampere-specific.** Once upstream carries a fix, a sync cannot lose it.
- **Merge the sync with a merge commit.** Rebase and squash rewrite its commits and drop the record that upstream's are in: the next sync meets them again as new, and the audit starts from the wrong base.

## Rules

Follow [CONTRIBUTING.md](CONTRIBUTING.md) in full, along with these agent-specific rules.

- **Preserve the fork's target.** Keep Ampere (`sm_86`) as the main GPU target when integrating upstream work. Leave existing upstream architecture paths intact and verify that new kernels and their callers work on `sm_86`.
- **Design the end state first.** Before writing code, design the architecture properly and read similar code. If a model already implements the feature, reuse that logic or make it shared. Do not propose features or improvements before testing them and checking the architecture.
- **Flag odd numbers.** Sanity-check every result before reporting it (size against speed, run-to-run spread, earlier numbers) and report anything odd with its suspected cause.
- **Read before answering.** Check the code, docs and existing results before stating a fact about Basalt.
- **Prevent duplicate PRs and require evidence.** Before proposing or opening a PR, check open issues and PRs for the same work. Don’t claim ABBA or KLD validation is complete unless the underlying run evidence is available, verifiable, and tied to the candidate and baseline revisions.
- **No amends, no force-pushes.** Always make new commits.
- **PR merges.** Use rebase and merge so commit messages keep their titles (prefer rebase and merge for larger commits; squash is fine for smaller commits). An upstream sync is the exception: it takes a merge commit (see Upstream syncs).
- **Don't push or publish anywhere** (GitHub, HF, any remote) without the user's approval.
- **Don't write tools nobody asked for.**
