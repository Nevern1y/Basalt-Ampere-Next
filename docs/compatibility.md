# Local inference: choosing and verifying a model

Use the [quick start](../README.md) first. No weights are bundled. `launch.py` is the common entry point. A filename, Hub tag, GPU size or architecture in source code is not a compatibility guarantee.

## What the checks mean

- `python launch.py --examples` lists public examples, not an allowlist. `--repo owner/repo --revision main` lists choices without weights. Select a file with `--artifact`, review license, sizes and the resolved SHA, then repeat with **that SHA** and `--download`. The optional `--download-dir` sets the snapshot root. A cache hit rechecks the files. For an interrupted download repeat the exact command; keep the partial directory intact. No model code, pickle checkpoints or credentials are included in a snapshot.
- `python launch.py --model PATH --plan --json` reports a decision or a structured refusal. Disk sizes are bytes, memory estimates are MiB. The plan is not an allocation. Device indices are physical, `cuda` is the worker ordinal. Use `--state DIR` for scratch, converted images and session data. Use `--components DIR` consistently for installation, checks and serving. Native registration uses `bin/basalt --capabilities [--model FILE]` and its `--gpu-plan`; a new native build must ship with its matching launcher. The capability report is an implementation inventory, **not** a hardware test log.
- `--inspect` registers on an ephemeral loopback port, checks `/health` and `/v1/status`, then stops without loading weights. Without a check flag, open `/library` to select a model and `/native` for native telemetry. A check may run the installed backend's no-allocation graph estimator. It cannot verify every weight or runtime operator before a load.
- `POST /v1/load` and `POST /v1/unload` take `{"model":"local"}`. The launcher runs one selected model at a time. `/v1/status` includes `local.state`, the plan and whether inference has completed. Loading and generation are different states. An active or queued request blocks a switch or unload (409); finish it or close the client stream. If memory is still held when checking the next model, unload first. After a failed load, inspect the local worker log, correct the cause and retry. The launcher releases idle workers after five minutes. Direct `basalt serve` retains the original multi-model router, pool and server configuration.
- To use a completely local install, stage the desired components and models first, set `HF_HUB_OFFLINE=1` and use `--model` or `--library` without `--allow-downloads`. Keep the local API private. The launcher accepts inline images, not arbitrary client file paths or remote URLs.

Example v2 config for `python launch.py --config local.json --entry local --plan --json` (paths relative to the config):

```json
{"version":2,"server":{"port":19940},"engine":{"scenario":"agent","max-context":8192},"models":[{"model":"model.basalt","alias":"local","gpu":[0,1],"gpu-mode":"peer","gpu-share":[3,1]}]}
```

## Backend boundaries

| Input | Local path | Restrictions |
|---|---|---|
| Basalt v2 / v3 | Native, NVIDIA `sm_86` (locally verified) or `sm_89` (compiled in dual-target Windows builds, untested locally) | Supports single-file v2, composite/zero-copy sidecar v3, and `experts.layout v8` mixed quants. Architecture, operator, quant, geometry, mode, template and section checks apply. CPU expert placement is not CPU-only inference. |
| GGUF v2/v3, single or split | `--install llama`, llama.cpp b13368 (MIT) | CPython 3.12 x64 launcher, Windows or glibc Linux. CPU, or CUDA component when CUDA 13 libraries are detected. Native `peer`/`split` are not llama.cpp modes. No external projector, tool execution or remote schema references. |
| Safetensors, single or indexed | `--install transformers`, Transformers 5.27.1 + PyTorch 2.16.0 CPU | Built-in causal LM, F16/BF16/F32, complete fast tokenizer, local text only, FP32 execution, one active generation. No remote model code or custom quantizers. See `serve/local/transformers.lock` for wheels. |

GGUF and Safetensors allow raw text completions; only use chat with a default template. Tools, Responses, JSON Schema, reasoning and images are **per-plan** features. Lack of a parser is not a tool call. The API never executes generated tools. Installers download separate third-party components covered by their own licenses; they are not part of the portable ZIP. `--gpu cpu` is the explicit CPU option for the two optional runners. Avoid assuming identical greedy results between CPU and GPU.

## Native model evidence

Run `bin/basalt --capabilities` (Windows: `bin\basalt.exe`) to see what is actually registered. Model-specific precisions and geometry checks remain in the native implementation. No head-only or registry-only result below implies a full load. The revisions are for reproducing index checks; do not download large weights before checking the license and capacity.

| ID | Pinned example / evidence | Important limit |
|---|---|---|
| `qwen4exp` | Swift Q4_K: local Windows `sm_86` generation; [public NVFP4 and MXFP8](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/e986e975935d96b01f491dd9f9bf4ca9dce112d5) (NVFP4 verified via v3 zero-copy sidecar, `experts.layout v8` mixed-quant kernel parity, DFlash2, MTP, and vision); [legacy NVFP4](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/48ac27498ea36dbcc56db55fe96eba6b4b05626a) | No DFlash2 across split. MXFP8 experts require one GPU (verified on real expert blobs, not full-pack generation yet). Legacy public generation on two cards is a community report. |
| `qwen35` | [27B dense](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/tree/531b0d26ccfb8d144b46d81a4f6ed295e75098b9) · metadata | Resident stack; exceeds 10 GiB on one card. |
| `qwen35moe` | [35B-A3B](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt/tree/e46bf8b2bb89e82f77b7de6782e1a262ecf45a15) · metadata | Shared dense implementation, resident experts, one GPU. |
| `gemma4` | **26B-A4B NVFP4-F8** · [Community verified — RTX 3060 12 GB](#gemma-4-on-rtx-3060) · Windows beta.2 `core`: 67.02 decode tok/s; beta.4 repeat: 604/607 tokens reused | One client, text only. 262,144 was the configured limit, not the measured prompt length. |
| `gemma4` | **12B dense / 31B** · compiled, need full-weight tests. [Local metadata checks: 12B and 26B-A4B](https://huggingface.co/jesdga/Gemma-4-Basalt/tree/7e2073bb9cfd8e5cc94765656d95c03668c3b676) | F8 row-scaled heads, sliding/full attention. The dense 12B exceeds 10 GiB. The 26B report does not cover either dense variant. |
| `inkling2` | [Mini NVFP4-MX8](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/tree/98f097d09dc22378360ed83602ecf41d7cad417a) · generated on Windows `sm_86` (RAM spill, DSpark `spec=16`, vision with VRAM return, checkpoint round-trip) | Repeated layer visits have independent KV. Expert spill requires RAM. The native loader uses a Q8_0 execution copy of the BF16 output head. |
| `deepseek41` | [Flash](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt/tree/052bec6e9c4ce4382107ef4cee23de8f2c2989b5) · metadata | Compressed attention, Engram and tiered experts; very large file. |
| `hy4flash` | [Hy4](https://huggingface.co/jesdga/Hy4-flash-Basalt/tree/fc0b6688915872ad3fbb1287372949061677f43c) · metadata | Also `hy_v4_flash`; latent experts, dense lead. Check license. |
| `ernie55` | [Flash preview](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt/tree/0f668d8fea0577d08942dc6b38bb735ef336b5c3) · metadata | MXFP4 experts, no image adapter. |
| `glm5next` | [Flash](https://huggingface.co/vwdubb/GLM-5.3-Flash-Basalt/tree/9ace52835cec1661f1b9b1bbb65782130cdd9d09) · metadata | Also `glm5-next`; KDA + MLA, no split. |
| `museglimmer` | Windows, RTX 3080 10 GiB: [Unbound STQ 3.50 / Attn4.00](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound-Basalt) with INT8 KV, 32K, DFlash 2 and vision; [ATX Compact](models/museglimmer.md#atx-compact-one-windows-run-per-profile) with FP16 and K7/V6 KV, 256,000 input tokens, text only, `--spec 0` | [@Sergey-LIC reported](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/4) UD-Q6_K_XL on two RTX 3090s without P2P (Linux, INT8 KV, 393216 context limit, DFlash 2 and vision). That report covers the original patch, not other packs or the integrated pipeline. |

Metadata here means bounded ranges of the published headers, tokenizer, indexes and layouts, **not** synthetic zero-filled weights being run. Different revisions can be incompatible. The old private model is not a requirement. [PR #1 by sacgsxr](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/1) reported a 3080 12 GB + 3060 12 GB on Ubuntu 24.04, CUDA 13.0 and GCC 13.3, `qwen4exp` only. Its 283 tests (8 skipped) and short generations are not local results or evidence of speedup. Community reports for any `metadata`-only adapter, Ada (`sm_89`), bare-metal Linux, or dual-GPU setup are welcome via the [hardware & model test report template](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/new?template=hardware.yml).

### Gemma 4 on RTX 3060

[@bassi-corner's hardware report (#6)](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/6) covers `Gemma-4-26B-A4B-it-NVFP4-F8.basalt` (18,425,226,881 bytes), not a local run or a benchmark of the current source build.

| Windows v0.3.0-beta.2 | Reported configuration and results |
|---|---|
| Hardware | Desktop RTX 3060 12 GiB, PCIe 4.0 ×16, Core i7-12700K, 64 GiB RAM. Windows build 26300, driver 621.24, CUDA 13.5. |
| Settings | NVFP4 experts, FP8 projections and head, FP16 KV, assistant drafter `--spec 7`, one running slot, 1,066 MiB VRAM reserve. Context limit 262,144. |
| Placement | Per layer: 19 of 128 experts on GPU (1.78 GiB total), 109 in pinned RAM (10.31 GiB), none on SSD. Nine CPU workers. KV pool 3.57 GiB. Load 3.6 s; 4,711 MiB VRAM and 30,692 MiB RAM free afterwards. |
| Method | `benchmark.py --suite core`, one client, seed 42. Aggregate server-side decode excludes prefill. TTFT runs to the first content delta. |
| Results | 1,159 output tokens in 17.2946 s of decode: **67.02 tok/s**. Median TTFT **901.1 ms**. See #6 for individual tasks. |
| Limits | `--prompt-cache 3`, 8,159 MiB conversation cache. The checkpoint pool was reported off; all requests showed zero reused tokens. The second Python task followed eight other requests, not an immediate repeat. This run did not establish reuse, full-context operation, image inference or answer accuracy. |

[The reporter's beta.4 retest](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/6#issuecomment-8187536494) used the same pack, one slot, `--spec 7 --scenario agent` and no explicit checkpoint limit. The pool held three 200 MiB checkpoints and a save. An immediate repeat read only 3 of 607 tokens; TTFT fell from 2.1 s to 0.4 s. This did not test switching back after a different conversation.

### Flash-Next on two RTX 3090s

[@Sugoi-TI's Linux report (#10)](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/10) confirmed generation on Qwen3.8-Flash-Next UD-Q4_K_XL. On beta.4, `peer` was much slower than `split` on those cards. The beta.4 Linux archive used CUDA fast compilation. On one SM86 GPU this alone reproduced millisecond-scale waits and FP32 row differences. The [low-memory build](building.md#tests) now keeps normal CUDA optimization. This is not a measurement of two-card throughput. To isolate the peer kernel, build with `BUILD_TESTING=ON` and run the following for each GPU:

```sh
cmake --build build --target dec_moe_parity
CUDA_VISIBLE_DEVICES=0 build/dec_moe_parity --peer-rings
CUDA_VISIBLE_DEVICES=1 build/dec_moe_parity --peer-rings
```

This sends synthetic Q4_K experts with alternating Q5_1 and Q8_0 down projections to one GPU, checks every returned row and reports host round trips for 1, 2, 4 and 8 experts. It does not measure inter-card traffic. For the full model compare the same prompts and expert placement on both versions with `bin/basalt --serve --model "$P" --gpu 1,0 --gpu-mode peer --kv int8 --max-context 262144 --wait-stats`. Compare the per-count waits with `split` and the reverse GPU order; share counters, not private prompts or logs.

### Public non-Qwen native example

On Windows, RTX 3080 10 GiB, 32 GiB system RAM, this 19,606,374,189-byte Apache-2.0 pack completed two streamed requests with identical 48-token outputs. The actual tier included 2,227 of 3,072 experts in RAM. A separate tokenizer check against the published tokenizer IDs matched 339/339 cases. The native loader checks the real remaining space after mapping experts and can move more experts to host memory **before** weight reads, without shortening the requested context. Sufficient free RAM and a supported pinned-memory path are still required.

```sh
python launch.py --repo jesdga/Inkling-2-Mini-Basalt --revision 98f097d09dc22378360ed83602ecf41d7cad417a --artifact Inkling-2-Mini-NVFP4-MX8.basalt --download
python launch.py --model models/3d50f51ec4b145c27ef781ffced8d6f1/Inkling-2-Mini-NVFP4-MX8.basalt --gpu 0 --spec 0 --max-context 4096 --alias local
```

In a separate run a competing CUDA process allocated 384 MiB after initial planning. The engine detected the measured shortfall, changed the spill from 2,207 to 2,653 experts **before** reading weights, and completed both requests at 4,096 tokens of configured capacity. This result covers one GPU, not concurrent peer placement.

### Modern packs

Give `launch.py --model` the **original** pack, not an execution image under `state/next/converted`. The launcher prepares and reuses that image automatically. Keep the original file in place: the image references its expert weights.

On Windows x64 with a 10 GiB RTX 3080 the complete **public NVFP4** revision `e986e975` generated with `--spec 0 --max-context 4096` and `--spec 7 --max-context 16384`. The second run exercised accepted DFlash2 proposals, function calling, Responses, three images with a schema, cancellation and recovery. Of 8,235 input tokens, 8,230 were reused after an intervening request. This does not imply bit-identical logits to a different implementation. On `main`, conversion creates a **Basalt v3 zero-copy sidecar** (~3.58 GiB for NVFP4 `e986e975`, ~11.2% of the 32.02 GiB source) instead of duplicating the experts as `v0.2.0-rc1` did. Inspect the pinned license and size before adding `--download`:

```sh
python launch.py --repo jesdga/Qwen4-35B-A3B-Basalt --revision e986e975935d96b01f491dd9f9bf4ca9dce112d5 --artifact Qwen4-35B-A3B-NVFP4.basalt
python launch.py --model models/77f70a1b7d5014fa3211fa73857af92f/Qwen4-35B-A3B-NVFP4.basalt --alias local --gpu 0 --max-context 16384 --spec 7
```

After the first load, `python tools/check_conversion.py SOURCE.basalt state/next/converted/IMAGE.basalt --full` independently decodes first, middle and last rows or draft blocks and checks every section digest. Do not supply a cache image from a different pack. The scalar reference checked 1,597,440 dense INT8 values, 6,144 head INT8 values, 2,052,864 HC and 76,032 MTP HC values, and 3,456 draft values against the image, with exact agreement at destination precision. This is a row sample, not a full logit comparison.

The **MXFP8** check for this release used real expert data, not full model generation. To reproduce from the source checkout (bash, CUDA host), use the same immutable revision. The first three expert blobs occupy the following range in this revision only. The kernel test compares SwiGLU and down results with double-precision CPU dot products over the same quantized activations. Thresholds are 0.002 and 0.00002 respectively, with denominator `max(1, abs(reference))` and no nonfinite outputs.

```sh
curl -fL --range 834666496-844398591 --max-filesize 9732096 -o experts.bin https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/resolve/e986e975935d96b01f491dd9f9bf4ca9dce112d5/Qwen4-35B-A3B-MXFP8.basalt
echo 'aa7911d6a71bba978997ee5aa0ba49f27092657e45a5d3faf1edbed1b00104b9  experts.bin' | sha256sum -c -
cmake --build build --target moe_mxfp8_test
build/moe_mxfp8_test --experts 2048 512 experts.bin
```

Measured maximum errors on WSL2 sm_86: 0.0003905 and 0.00000007823. This does not exercise the full MXFP8 pack, its head or its drafter.

The source of the v0.7.2 layout is [upstream c696074a](https://github.com/jesdga95/basalt/tree/c696074aa19b348df8efcdf2ce5da31f3a61293e); the later upstream surveyed was [b9aacfdb](https://github.com/jesdga95/basalt/tree/b9aacfdb5876042345dfce9b7ff4e742d659ba0b). Use the launcher, not a direct binary load, for modern rows. The plan gives `cache_bytes` **in addition** to the source. On `main`, `tools/convert/modern.py` writes a **Basalt v3 zero-copy sidecar** that references the original pack's `experts` section through a SHA-256 `parts` manifest instead of copying it (`check_conversion.py --full` checks `runtime_version=3` and every section digest). Row INT8 codes retain FP32 scales, E4M3FN HC values multiply BF16 row scales and round once to BF16, and Q8_0 draft blocks expand to BF16; experts stay in the original pack untouched. Earlier `v0.2.0-rc1` builds wrote a full v2 copy instead (shown below for comparison). This is not byte aliasing `hc_fp8` to `hc8`, nor a promise of the same logits as an upstream tensor-core implementation. Keep backups and free space. Only remove generated `state/next/converted` images when stopped; the original pack remains usable.

| Source | Source bytes | v0.2.0-rc1 (v2 copy) | `main` (v3 zero-copy sidecar) |
|---|---:|---:|---:|
| Legacy NVFP4 `48ac2749` | 45,373,384,493 | none | none |
| NVFP4 `e986e975` | 34,384,266,513 | ~35.2 GB | ~3.58 GiB (~11.2%) |
| MXFP8 `e986e975` | 61,871,688,510 | ~62.2 GB | sidecar only (experts referenced, not copied) |

## Failures before loading

| Code | Action |
|---|---|
| `unsupported_format`, `unsupported_arch`, `unsupported_quant` | Check the architecture and encoding against the installed implementation. Changing the suffix does not convert weights. |
| `not_built`, `backend_missing` | Install the matching component or select a binary including this adapter. |
| `ambiguous_artifact`, `missing_shard`, `invalid_artifact`, `incompatible_layout`, `integrity_error`, `revision_mismatch` | Select the exact entry point, verify the pinned commit and restore a complete unmodified set. |
| `unsupported_feature`, `unsupported_gpu` | Review `features`, visible physical GPUs and `build_archs`. Remove incompatible options explicitly. |
| `insufficient_vram`, `insufficient_ram`, `insufficient_disk` | Check per-device headroom, context, slots and conversion space. Unload the current worker, or choose a smaller variant. |
| `resource_busy`, `port_unavailable` | Cancel or finish requests, unload the conflicting instance, or choose a free `--port`. No process is stopped by name. |

## External verification

Use a disposable directory per run. `P` below is an actual local file, **not** a URL. Choose a pack that supports the requested mode. Under `--spec 0` there is no drafter. For modern packs native direct diagnostics require the prepared image. Use the launcher plan for all formats.

```sh
P=/models/model.basalt
b=build
ctest --test-dir "$b" -L cpu --output-on-failure
ctest --test-dir "$b" -V -R '^(adapter_builtin_test|gpu_select_test|gqa_attn_parity|mmvq_multi_parity|cvec_parity|peer_share_parity|gdn_head_split_parity)$'
for order in 0,1 1,0; do
  for mode in peer split; do
    bin/basalt --model "$P" --gpu-plan --gpu "$order" --gpu-mode "$mode" --gpu-share 3,1
    python launch.py --model "$P" --gpu "$order" --gpu-mode "$mode" --gpu-share 3,1 --max-context 8192 --spec 0 --plan --json
  done
done
python launch.py --model "$P" --gpu 0,1 --gpu-mode peer --max-context 8192 --spec 0 --alias local
```

From another terminal run `python tools/check_local.py --unload` and `python tools/check_native.py --repeat 512` for a compatible chat model. The latter is a quality test, not a general load test. Save the tool JSON only; it excludes prompts, generated answers, hardware UUIDs and private paths. Report card models, memory, order, share, driver, compiler and skipped tests. A one-card rank fallback is not a transport check. Repeat with `split`, reverse the order, and test mixed 86+89 separately. A visible 2070 must be refused when selected, not when omitted.

For session adapters supporting direct conformance use the model's own tokens: `bin/basalt --model "$P" --gpu 0 --max-context 8192 --tokens-file prompt.ids --max-new 16 --diag-gpu-check --diag-gpu-trace ref.bin`, then the same command replacing `--gpu 0` with `--gpu 0,1 --gpu-mode split` and `--diag-gpu-trace` with `--diag-gpu-ref`. Expect identical input IDs; report greedy agreement, KLD and first differing step. For the native Qwen4 serving path instead use `python tools/gpu_identity.py bin/basalt --model "$P" --ref-flags '--gpu 0' --mode-flags '--gpu 0,1 --gpu-mode split' --prompts conv,struct --tokens 16 --logits -- --kv int8 --spec 0 --adapt-swaps 0 --diag-main-card-bits --diag-fixed-experts`. Do not share traces or raw logs. Frozen GQA hashes are per SM; numerical reference tolerance is 0.005 absolute. Never replace a frozen hash on a failed run.

## Controlled native comparison

The v0.1.0 launcher has no switches to fix both expert tiers. To compare the **native servers** instead of their launchers, run the following on Windows with the old and new ZIPs in different fresh directories. Use a dedicated idle GPU. The tool checks the profile digest and actually placed experts, starts each leg with isolated state, and refuses to count a run when baseline VRAM varies by more than 256 MiB. The shared planning step is outside startup timing. Driver caches and OS file caches are not forcibly flushed. Different host budgets and adaptive placement can change rounding and therefore greedy text.

```sh
python tools/paired_native.py --baseline OLD_DIR --model MODEL.basalt --expert-cache 1450 --resident-budget-gib 10 --context 16384 --spec 7 --workers 7 --tokens 128 --work-root BENCH_DIR
```

### Local result: Windows, RTX 3080 10 GiB, Swift Q4_K

v0.1.0 vs v0.2.0-rc1, one client, the fixed-tier command above. Two fresh processes per arm, five requests per process, 312 fresh prompt tokens and 640 accepted output tokens, plus a separate warm cache probe. Actual placement in all four runs: 1,553 GPU slots, 10 GiB expert RAM, 3,053 SSD experts. Greedy output hashes agreed at the same point in the sequence across both builds. The first Python answer and the answer after intervening requests differed on **both** builds; an immediate cache probe reused 62 tokens and matched the preceding answer. Unload and process exit succeeded. Values are means [min–max] for two runs, not confidence intervals.

| Metric | v0.1.0 | v0.2.0-rc1 |
|---|---:|---:|
| Registration, s | 1.516 [1.469–1.563] | 1.492 [1.438–1.547] |
| Registration + load, s | 16.844 [16.813–16.875] | 16.813 [16.735–16.891] |
| Median TTFT, ms | 703 [688–718] | 680 [672–688] |
| Prefill total, ms | 3892.6 [3865–3920] | 3851.9 [3847–3857] |
| Decode, accepted tokens/s | 50.00 [49.89–50.11] | 49.54 [49.26–49.82] |
| Peak device memory, MiB | 8176 [8084–8268] | 8073 [8060–8086] |
| Peak tree RSS, MiB | 16717.5 [16717–16718] | 16720 [16720–16720] |

Decode was 0.92% lower in this series. The sample does not establish a cause or general speed change. This is **not** a comparison of launcher overhead. A separate run through the default launchers completed and unloaded but failed the equality gate: free VRAM changed, resulting in 2,009–2,416 GPU slots and different continuations. Even a fixed request for 1,900 slots let the desktop reserve shrink one cache from 2,035 to 1,973 slots after placement. The tool now flags such resizing; keep headroom rather than disabling the reserve.

For Swift, 32 greedy IDs per fixture (`conv,struct,prose`) agreed with v0.1.0 at `--spec 0 --diag-fixed-experts` and 6 GiB resident budget. All 96 top-five ID lists and reported log probabilities agreed within 1e-5. The old binary does not emit row hashes in solo mode. Two runs of the new binary matched on 157 rows, including prompt processing. This proves repeatability on this path, **not** cross-version full logit identity. A trace without valid hashes is an unavailable diagnostic rather than a numeric mismatch.

### Local result: `main` vs `v0.2.0-rc1` (Windows, RTX 3080 10 GiB, Swift Q4_K)

After the unified GPU budget, SM-adaptive staging, SSD/RAM-aware `LayerCost` scheduler, and WDDM bugfix work on `main`:

- **Fixed-placement `ABBA`** (`paired_native.py`, identical placement): decode **53.59 → 54.71 tok/s (+2.09%)**, median TTFT **−2.82%**, `vram_after` **1.000×**, with 100% parity (`ok`, `effective_match`, `quality_match`, `repeat_match`, `cache_reuse_match`, `process_clean`).
- **Auto placement `ABBABAAB`** (4 fresh runs per arm, `core` 128, `agent`, DFlash2, INT8 KV): decode **82.21 → 84.41 tok/s (+2.67%)**, wall **53.97 → 55.32 tok/s (+2.50%)**, prefill **229.52 → 235.87 tok/s (+2.77%)**, median TTFT **475.48 → 464.47 ms (−2.32%)**, WDDM startup cache shrink **4/4 → 0/4**, stable `7/7` CPU pool calibration on **4/4** runs, and clean VRAM unload on every run.

## Packaging

From a source checkout after validation, use `python tools/package_local.py --build build --output dist`. The packager checks the compiled inventory, collects only runtime files, installs hash-pinned wheels and writes manifests and an archive SHA-256. To package offline, first run `python -m pip download --only-binary=:all: --no-deps -r requirements-windows.txt -d wheels` on the target platform and add `--wheels wheels`. Weights, state, optional runtimes and comparison binaries are excluded. Compare `sha256sum` or `Get-FileHash` with the `.zip.sha256` file. Extract in a new directory; on Linux use `unzip` to preserve executable bits. Keep the previous directory and its own cache for rollback. Never merge directories over an active server.

For reproducible Windows comparisons use a **fresh disposable extraction** of the old v0.1.0 package with the same compatible pack: `python tools/paired_native.py --baseline OLD_DIR --model MODEL.basalt > paired.jsonl`. This runs ABBA with fixed limits, one client, fresh servers, synthetic prompts and no tool execution. `startup_s` includes registration and load. The first prompt includes warm-up. TTFT is measured at the first content or reasoning delta, decode counts accepted tokens only, VRAM is device-wide and RSS is the summed process tree (shared pages can be counted more than once). Do not report the result as an isolated kernel speedup.
