# Muse Glimmer 1.5

Meta's Muse Glimmer 1.5 30B (Apache-2.0): text, images and video, with Meta's DFlash 2 drafter. Runs with the same command
as any model: `basalt serve PACK`. What it supports next to the others: [models](index.md). Rounding and quality:
[precision](../precision/museglimmer.md).

## Pack

`Muse-Glimmer-1.5-30B-NVFP4.basalt` ([Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt), 17.98 GiB),
or build it from Meta's NVFP4 release and its `assistant` checkpoint (the drafter) with `tools/convert/convert.py
--checkpoint DIR --drafter DIR` (16.24 GiB without `--drafter`). Every tensor in it is the release's bytes, the vision
tower's included, and `convert.py --verify` checks that ([model file](../model-file/museglimmer.md)).

### ATX Compact

An existing text-only [ATX Compact import](../model-file/museglimmer.md#atx-compact-gguf) needs no reconversion.
Start with one slot and the original arithmetic:

```sh
python launch.py --model Compact.basalt --gpu 0 --max-context 65536 --max-running 1 --vision off --spec 0 --kv fp16 --atx-activations fp16 --ram-reserve-mib 4096
```

Dense models target **384 MiB** of free VRAM on Windows and WSL2, or **256 MiB** on native Linux, when
`--vram-reserve-mib` is omitted. An explicit value replaces the default. Values below **256 MiB**
(Windows/WSL2) or **128 MiB** (Linux) are rejected, not rounded up. The reserve is free space in
addition to current desktop use, not a cap on Windows itself. Increase it if other GPU applications
may start during generation. A reserve cannot prevent an unrelated process from taking memory.

`--kv int8` compresses the attention cache, not the inputs to the projections. `--atx-activations int8`
quantizes the rotated inputs in both prompt and decode, except for the shared Q, gate, K and V input to
global attention. That input stays in FP16 even when the resulting keys and values are stored in INT8.
The library's **Dense KV** and **ATX activations** controls are independent. Either option can
change logits and generated tokens. Keep both at FP16 for accuracy-sensitive work.
Check the registered plan and the settings **at load**; use **Model default** for other families.
For all-ATX targets, `--dense-prefill int8` changes only the rotated gate/up input on prompt tiles.
Attention and down projections, short decode-path prefixes, and all verification rows retain A16.
Do not combine it with `--atx-activations int8`, which also changes decoding. Prefixes from these
modes cannot be exchanged. Use `--dense-prefill fp16` or omit both overrides for the original arithmetic.
On a small card, the useful speed depends on free VRAM and how much of the context is already occupied.

A [companion](../model-file/museglimmer.md#optional-atx-dflash-2-companion) adds the neural drafter without
replacing the original target. Select `--model Compact-Draft.basalt --spec 8` to try it. ATX uses linear
verification with at most 16 rows including the anchor. The drafter defaults to off: it can push enough target
weights out of VRAM to make generation slower. The native worker can also try repeats without a companion:
`bin/basalt --serve --model Compact.basalt --gpu 0 --max-context 65536 --max-running 1 --spec 8 --suffix-draft 3`.
With `--spec 0` neither source proposes tokens. To revert, select the standalone target and FP16 defaults.

`launch.py --dense-draft lookup` (native `--drafter lookup`) uses history even with a companion and does not load
its weights. `--dense-draft auto` estimates both placements before launch. It prefers history if the companion is
absent, shrinks the automatic context, adds host spill or exceeds the estimated budget. This is an admission
heuristic, not a speed prediction. `--dense-draft dflash2` requires a companion. These explicit choices use
16 verification rows unless `--spec 2..16` is supplied. Omit `--dense-draft` when disabling speculation.

For a single ATX request, the worker can pause neural proposals and try them again
if measured time per emitted token favors a plain pass. Transfer bytes break close ties. A pause keeps the
loaded weights and updates the draft context; it does not free the companion's VRAM. A resident target or a
global KV footprint at least as large as a transfer pass triggers a plain timing sample. Conflicting repeats
stop at the last prefix supported by a majority of matching sources. `--reproducible`, shared batches,
grammar, logprobs and penalty histories keep their existing window rules. `--draft-log FILE` records eligible
rounds as `G draft|copy|plain rows emitted milliseconds H2D_bytes` (streamed weights only).

### STQ packs

Dense STQ-Trellis (`PAIR1`) packs use Hadamard-rotated trellis coding and adaptive per-projection mixed-bitrate
allocation directly from `meta-models/Muse-Glimmer-1.5-30B` BF16 (1.50 to 4.00 bpw, type IDs 192..212 in the `stq`
section) while keeping the token embedding, output head (`1.41 GiB`), norms, ViT-G/14 vision tower (`1.61 GiB`) and
DFlash 2 drafter (`1.74 GiB`) in their original formats ([model file](../model-file/museglimmer.md#stq-packs),
[precision](../precision/museglimmer.md#stq-packs)). They run on a single card or across cards with `--gpu-mode split`,
including `--spec 16`, `--max-running` continuous batching, and `--vision dynamic`. Published on
[Hugging Face](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) (4-tier lineup):

| Pack | Avg bpw *(MLP / Attn)* | Text weights | File size | Target GPU tier |
|---|---:|---:|---:|---|
| `Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt` | 3.59 *(3.50 / 4.00)* | 11.93 GiB | 15.32 GiB | 24 GB / 2× 16 GB split *(or 1× 16 GB `--spec 0`)* |
| `Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt` | 3.09 *(3.00 / 3.50)* | 10.47 GiB | 13.86 GiB | 16 GB all-in *(+DFlash 2 + Vision + 128K KV)* |
| `Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt` | 2.59 *(2.50 / 3.00)* | 9.00 GiB | 12.39 GiB | 12 GB *(text + 128K KV)* / 16 GB *(all-in + 256K+ KV)* |
| `Muse-Glimmer-1.5-30B-STQ-2.00bpw-Attn2.50.basalt` | 2.09 *(2.00 / 2.50)* | 7.54 GiB | 10.93 GiB | 12 GB all-in *(+DFlash 2 + Vision + 128K KV)* |

Each `.basalt` file bundles both the `1.74 GiB` DFlash 2 drafter (loaded only when `--spec > 0`) and the `1.61 GiB`
vision tower (staged in pinned host RAM with `--vision dynamic`, `0 GiB` idle VRAM). Prefer `--kv int8` (`~0.31 GiB`
at 32K, `~0.95 GiB` at 128K) over `--kv nvfp4` to preserve STQ fidelity:

```sh
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt --gpu 0,1 --gpu-mode split --kv int8 --max-context 524288 --spec 16 --vision dynamic
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt --gpu 0 --kv int8 --max-context 131072 --spec 16 --vision dynamic --vram-reserve-mib 300
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt --gpu 0 --kv int8 --max-context 131072 --spec 0
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-2.00bpw-Attn2.50.basalt --gpu 0 --kv int8 --max-context 131072 --spec 16 --vision dynamic --vram-reserve-mib 300
```

### 8-bit packs

`tools/convert/convert.py --checkpoint BF16_DIR --drafter DIR --vision-from NVFP4_DIR` builds an MXFP8 pack (type 46) from
Meta's BF16 checkpoint: the token embedding, the head and every layer's projections rounded to E4M3 codes with a
power-of-two scale per 32 values, the norms as the checkpoint stores them. The BF16 checkpoint's tower is not converted:
the vision tower comes from the NVFP4 release named by `--vision-from` and the drafter from its own checkpoint, both byte
for byte as in the NVFP4 pack (30.14 GiB with both). It is served with the same command and the same options; the engine
takes the format from the pack's tensor types ([model file](../model-file/museglimmer.md#8-bit-packs),
[precision](../precision/museglimmer.md#8-bit-packs)). It is closer to the BF16 model than the NVFP4 pack (mean KLD 0.0084
against 0.0493) and decodes at about half the speed ([speed](#8-bit-and-nvfp4-packs)).

## Architecture

The `museglimmer` architecture (code in `src/models/museglimmer`): 52 layers, 6,656 wide, dense.

- **Attention:** 32 query heads, 2 key/value heads of 128. Every fourth layer (3, 7, ..., 51) attends every position with
  no rotary positions; the other 39 attend a window of 2,048 with NeoX rotary positions. Queries and keys pass a weightless
  RMS norm, the queries scaled by a learned constant; a sigmoid gate per query channel on the attention's output.
- **MLP:** SwiGLU, 19,968 wide.
- **Norms:** centered RMS norms (weight 1 + w) before and after the attention and the MLP; the embedding's rows pass a
  weightless RMS norm.
- **Head:** 202,048 tokens, softcapped (`20 tanh(x / 20)` after a fixed scale).

## Arithmetic

- **Weights:** every product reads the release's NVFP4 codes, E4M3 scales and FP32 tensor scale as stored.
- **Decode:** the projections and the head read their weights once per window of up to 16 rows against bf16 activations;
  the attention splits each row's keys in chunks by its own position on the fp16 tensor cores (the query as two fp16 terms)
  and merges them, so a row's result does not depend on the rows beside it.
- **Prompt:** chunks of up to 2,048 positions, each ending at a multiple of 2,048 (a piece that ends within its chunk's
  first 16 rows runs as a decode window), so a prompt's rows get the same arithmetic in one call or in parts, unless a
  part ends within a chunk's first 16 rows. Every product runs W4A4 on the FP4 tensor cores: the MLP's activations
  rounded to NVFP4 with the release's static input scales (the SwiGLU and its rounding in one kernel), the attention
  projections' (the normed residual, the gated attention) with per-token scales. The attention runs flash style on the
  fp16 tensor cores. The chunk does not run the head.
- **Prompt precision, measured:** rows whose context was read as a prompt (every 32nd assistant row of the quality
  suite's conversations, 10,151 rows, `--kv int8`), against Meta's BF16 model and against the NVFP4 release
  as vLLM serves it (mean KLD over the top 256 / its p99 / same top-1):

  | prompt attention projections | vs BF16 | vs the NVFP4 release in vLLM |
  | --- | --- | --- |
  | W4A4, per-token scales (this path) | 0.0612 / 0.691 / 92.32% | 0.0430 / 0.472 / 93.60% |
  | A16 (the release's recipe) | 0.0534 / 0.618 / 92.77% | 0.0354 / 0.383 / 94.37% |

  Decode is A16 either way.
- **STQ packs (`PAIR1`):** decode windows (`T = 1..64`) decode trellis weights on the fly against FP16 activations using
  overflow-safe FP16 block-MMA accumulation with FP32 outer folding, preserving exact 32-bit row identity across batch and
  window widths, CUDA graph replay, and `--gpu-mode split`. Ampere uses FP16 prompt products with FP32 accumulation;
  prompt and decode arithmetic are distinct. STQ activation scratch reuses attention buffers after their last read.

### Optional INT8 prefill

For dense STQ `PAIR1` packs, set `BASALT_STQ_PROMPT_Q8=1` **before starting the server**. In PowerShell use `$env:BASALT_STQ_PROMPT_Q8 = '1'`; in a Linux shell use `export BASALT_STQ_PROMPT_Q8=1`. Run your usual launch command. The engine log should show `STQ prefill: experimental INT8`. Unset the variable or set it to `0` and restart to return to FP16. No other value enables INT8.

Only STQ prompt projections change. This is not `--kv int8`, does not convert a pack, and does not change the decode kernels. Quantizing activations and weights may change the generated tokens. The extra workspace depends on model shape and chunk capacity; allow about 250 MiB per GPU for Muse 30B at 2,048 rows. The [author's two-card measurements](https://github.com/Nevern1y/Basalt-Ampere-Next/pull/9) are for STQ 3.50, not ATX or a speed guarantee on a single GPU.

## Memory

The NVFP4 checkpoint has 14.6 GiB of weights on the main card (26.8 GiB for an 8-bit pack). Each slot's 39 local
layers keep the 2,048-position window and room for a prompt chunk: 2,304 positions for ATX Compact, 4,128 for
checkpoint packs. The 13 global layers grow with
`--max-context`, up to 1,048,576:

| `--kv` | per position (13 global layers) | a cell (a layer's keys, or values, at one position) |
| --- | --- | --- |
| `fp16` (default) | 13 KiB | 512 bytes |
| `int8` | 6.9 KiB | 272 bytes: 256 signed codes, an FP16 scale per 64 channels (32 with INT8 ATX activations, using the same padding) |
| `fp8` | 6.5 KiB | 256 bytes, unit-scale E4M3 |
| `rotated`, `rotated-lsa` | 6.5 KiB | 256 bytes, mixed FP16/INT8/INT4 with a per-head rotation |
| `fp16-lsa` | 13 KiB | 512 bytes, FP16, experimental sparse attention |
| `nvfp4` | 3.7 KiB | 144 bytes: 128 bytes of E2M1 codes (two channels a byte) and 16 E4M3 scale bytes, a scale per 16 channels |

`nvfp4` is Meta's recipe for the release (its model card and GETTING_STARTED: global layers NVFP4 in 1x16 blocks without a
tensor scale, sliding-window layers BF16): only the 13 global layers' cells are quantized, and the 39 rings stay fp16. A
group's scale is its largest magnitude divided by 6 rounded to E4M3, and each channel takes the nearest E2M1 code
(0, 0.5, 1, 1.5, 2, 3, 4 or 6, ties to the even code) against that scale; a decoded value is exact in fp16. `fp8` and `int8`
quantize the rings too. Every reader decodes the cells to fp16 tiles for the same attention: a decode window, a prompt chunk
(the same tensor-core kernel), the slots' batch windows, a split's cards, a parked conversation's cells (stored as
quantized) and a tree window's kept path.

`--kv rotated` is experimental. It keeps the window layers in FP16, rotates global Q/K/V independently per
head, saves the largest magnitude in each group of 32 in FP16 and uses the largest rounding errors to choose
which INT4 codes to refine to INT8. The gate runs after the inverse transform. No conversion or map is needed.
`--kv rotated-lsa` adds query-dependent sparsity; `--kv fp16-lsa` isolates that choice without KV compression.
Both score all keys. They omit the contribution of a historical value tile only when its scores are negligible
relative to a retained score, protecting at least the first 128 and latest 256 positions. Ambiguous or short
histories use full attention over the selected KV format. This is not a trained LSA index. These opt-in
profiles can change outputs and are not accuracy or speed guarantees. Use `--kv fp16` for the original path.

### Single-GPU KV profiles: ATX Compact

FP16 is the default. `--kv compressed` requests `hybrid-kvarn7v6`, not K4. Check the resolved format
at startup. No compact profile is substituted if the requested format does not fit. Compression can
change outputs; use `--kv fp16` when the original arithmetic matters.

**Quality.** Five identical 16,428–31,457-token prefixes, 512 teacher-forced assistant positions each
after sealing. KL and top-1 use all 202,048 vocabulary entries against FP16 on the same weights with
A16 inputs and speculation disabled. The adaptive quality test used `--kv-resident 4096`.

| KV | Attention | Mean KL (nats) | P99 KL | Top-1 matches |
| --- | ---: | ---: | ---: | ---: |
| FP16 | full | 0 | 0 | 2560/2560 (100%) |
| `compressed` (K7/V6) | full | 0.000802 | 0.013492 | 2538/2560 (99.14%) |
| `hybrid-kvarn4` | full | 0.008088 | 0.117888 | 2500/2560 (97.66%) |
| `hybrid-kvarn4-lsa` | adaptive, 4096 | 0.012308 | 0.191157 | 2487/2560 (97.15%) |

K7/V6 passed the ATX sample gate (mean KL ≤ 0.001 nat, top-1 ≥ 99.0%). On 12 paired requests
(T=0, low reasoning, limit 512), the **pass/fail decisions agreed on 12/12**. Both passed 9/12:
1/4 coding, 4/4 math and 4/4 tool calls. The same three coding answers reached the token limit.
This checks answer structure, math and tool arguments, not identical text or executable correctness.
HumanEval+ pass@1 was not measured; it requires a separate isolated EvalPlus run.

**Experimental only:** K4/V4 and K4/V4 + Adaptive LSA missed the quality gate. In a separate 2,048-token
run of the same build with automatic residency, K4 + LSA decoded at 16.19 vs 23.76 tokens/s for FP16
(31.9% lower throughput). There were no selector queries at that depth. This compares whole profiles
with different placement, not the isolated cost of the selector.

### Journal formats

`--kv hybrid-kvarn4` uses full attention,
a head-wise rotation and [KVarN](https://arxiv.org/abs/2606.03458) dual-axis scaling. The first 128 and at least
4,096 recent positions stay in FP16. Before the first seal (position 4,352 on ATX), attention uses the
ordinary FP16 basis and tile order. Later queries rotate the original rows as needed, without changing
a saved prefix. Older experimental journal snapshots are incompatible. The body takes 17,920 bytes per 128 positions per KV head,
including scales. `--kv hybrid-kvarn3-qjl` shortens that tail to 2,048, uses 3-bit codes on both planes and adds a
[one-bit residual sketch](https://arxiv.org/abs/2504.19874) to the key scores. It costs 16,128 bytes per page
plus a query projection buffer. Both keep the local windows in FP16. The same group is never sealed from a future
or rejected token. The packed layout is internal and is not interchangeable with other engines' journals.

`--kv hybrid-kvarn7v6` trades body size for finer keys and values. It uses full attention, a rotated
128-position FP16 sink and at least 4,096 recent positions in rotated INT8 (32 values per FP16 scale).
Older pages are sealed from those same decoded INT8 rows. The stored 7-bit keys and 6-bit values take
28,160 bytes per 128 positions per head including scales (6.875 bits per value, **not** K4/V4).
The window layers stay FP16. Rotation starts at position zero, so even a short prompt can change.
This single-GPU profile is opt-in and does not accept `--kv-resident`.

`--kv hybrid-kvarn4-lsa` allows host pages for one running session. The planner tries to avoid weight streaming;
`--kv-resident N` caps the on-card **body**, in multiples of 128 from 4096. The FP16 journal, index,
bounded cache and one-layer prefill staging are additional. With a host tier the engine budgets pinned RAM
for the entire sealed body. Under pressure it can move the remaining sealed pages there and release their
VRAM and the lookup cache. This changes transfer cost, not the history, selection threshold or precision.
The slot can use GPU storage again after parking. Until the cap is reached, attention
is full. Prefill and the first global layer always use all keys. Other decode layers rank pages using rotated
key extrema and half-page means. The selector protects high-mass prompt regions, keeps at least a quarter of
sealed pages and returns to full attention on diffuse or uncertain scores. These scores are not a guarantee of
retained attention mass. A fallback may read every host page over PCIe. Check `dense-policy` at startup and
**At load** in the library. All journal modes can change answers; `--kv fp16` is still the default.

On ATX Compact, `--kv int8` reads prompt keys and values in tiles. Raising `--max-context` still costs
space for the cache itself, but does not reserve another full-length FP16 copy of the active layer.

### ATX Compact: one Windows run per profile

RTX 3080 10 GiB, PCIe 3.0 ×16, one slot, `--max-context 257024 --spec 0 --reproducible --profile`.
Each worker read one growing archive. The two profiles received identical input IDs and read the same
number of new tokens at every step. PP = new tokens per second; TG = 63 intervals between 64 emitted
IDs, in tokens/s. Free = card-wide VRAM before that worker started. Local = peak sampled job-local
VRAM during the request. Spill = host-resident streamed weights at load, not transfers per token.
Memory is in MiB. Graphs indicates actual CUDA graph replays (zero for both workers).

| KV | Input | Read | IDs | PP | TG | Free | Local | Spill | Graphs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 2048 | 2048 | 64 | 752.36 | 25.78 | 8818.65 | 8192 | 3724.7 | Off |
| K7/V6 | 2048 | 2048 | 64 | 772.13 | 22.78 | 8090.78 | 7676 | 3402.9 | Off |
| FP16 | 32768 | 30815 | 64 | 829.64 | 12.84 | 8818.65 | 7740 | 3724.7 | Off |
| K7/V6 | 32768 | 30815 | 64 | 767.05 | 15.81 | 8090.78 | 7674 | 3402.9 | Off |
| FP16 | 65536 | 32863 | 64 | 746.29 | 9.32 | 8818.65 | 7658 | 3724.7 | Off |
| K7/V6 | 65536 | 32863 | 64 | 621.74 | 11.66 | 8090.78 | 7706 | 3402.9 | Off |
| FP16 | 131072 | 65631 | 64 | 641.54 | 5.53 | 8818.65 | 7698 | 3724.7 | Off |
| K7/V6 | 131072 | 65631 | 64 | 487.96 | 8.54 | 8090.78 | 7786 | 3402.9 | Off |
| FP16 | 256000 | 125023 | 64 | 457.31 | 3.78 | 8818.65 | 8350 | 3724.7 | Off |
| K7/V6 | 256000 | 125023 | 64 | 335.20 | 5.37 | 8090.78 | 7786 | 3402.9 | Off |

At 256,000 input tokens, compressed decode was 42.1% faster, but prefill was 26.7% slower. At 2,048,
compressed decode was 11.6% slower. These are single observations with different starting free VRAM
and weight placement, not a guaranteed speedup. A short answer can take longer with compression.

**Retrieval (NIAH).** One three-digit key per depth, in the same compressed session, 32-token limit.
Each exact answer ended naturally after two IDs. No new session or cold reread between depths.

| Input | Needle position | Reused | Expected | Answer | IDs | Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32768 | 982 | 32673 | 638 | 638 | 2 | PASS |
| 65536 | 19605 | 65441 | 247 | 247 | 2 | PASS |
| 131072 | 49398 | 130977 | 519 | 519 | 2 | PASS |
| 256000 | 98153 | 255905 | 853 | 853 | 2 | PASS |

The engine targeted 384 MiB. The monitor stopped below 256 MiB free, on CUDA OOM, on more than
800 MiB of observed external Local growth, or on a missed or dropped frame. Existing host, thermal
and responsiveness safeguards stayed active. Unload Δ is the change in **whole-card used memory**.
A negative value means the card had more free memory at the end.

| Test | Free start | Min free | External peak Δ | Unload Δ | DWM p50/p95/max (ms) | Missed/dropped | PIDs left |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MoE | 8104.97 | 7240.18 | 64.70 | -2.19 | 13.33/13.93/35.27 | 0/0 | 0 |
| FP16 | 8818.65 | 389.25 | 109.51 | 29.66 | 13.32/13.86/1340.12 | 0/0 | 0 |
| K7/V6 | 8090.78 | 361.17 | 23.50 | -699.99 | 13.32/13.84/27.36 | 0/0 | 0 |
| D | 8797.58 | 379.46 | 804.16 | 106.50 | 13.32/13.87/29.27 | 0/0 | 0 |

The compressed worker exited normally, but its card-wide change exceeded the ±32 MiB return check.
At 211 s, card usage fell by about 713 MiB while the job stayed at 7,660 MiB. The starting desktop
was not reproduced. During the FP16 256,000-token request, the primary sampler paused twice for
about 1.3 s. The independent observer recorded 101 and 96 flushes (max 14.17 ms) in those intervals.
Reported memory peaks are samples, not continuous bounds.

**Cancellation and prefix reuse.** In a separate compressed session, the worker acknowledged STOP
in 397 ms. The next request reused 36,608 positions and read another 12,032. The monitor stopped the
rest of the test when external Windows GPU memory use rose by 803 MiB, with 1,074.57 MiB still free.
After exit the process tree had 0 MiB of residual Local memory. The resumed answer did not finish,
so this does not measure steady-state memory use across repeated requests.

| Request | Input | Reused | Read | Output IDs | Result |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mid-prefill STOP | 73728 | 0 | 37120 | 0 | Cancelled |
| Immediate retry | 73728 | 36608 | 12032 | 0 | Monitor stop |
| Growth 1 | 81920 | — | — | — | Not started |
| Growth 2 | 90112 | — | — | — | Not started |

## Slots

On one GPU, `basalt serve` sizes the slots automatically. When the projections do not fit in VRAM, the engine
streams them from pinned RAM over PCIe and Auto uses one slot to minimize traffic. With resident projections,
Auto admits more slots without moving projections to RAM. `--max-running N` requests up to 64 concurrent slots
([running](../running.md#concurrent-requests)); extra slots may require more transfers and slow a single request.
The KV pool backs the logits, drafter rings and attention cells as conversations grow
([continuous batching](../architecture/continuous.md)). The context limit is per conversation, not a guarantee
that every slot can fill it simultaneously. A streamed model reads incoming prompts between decode rounds.
When memory is tight, the engine reads just the selected BF16 rows of DFlash's candidate tables from pinned RAM.
Between image requests, spare vision and unbacked KV capacity can cache packed projections. A growing
conversation or an image takes priority over those copies. Decode can reuse the prompt workspace. A short
prompt takes back only the part it needs, so weights in the unused part can survive across turns without another
transfer. The amount streamed per round therefore differs from the pinned weight size at startup.
On a paging GPU, a streamed load can back additional projections with pinned RAM even for a short context.
The engine targets the larger of the reserve and the measured gap between CUDA and spendable VRAM
as reclaimable space, subject to whole matrices, staging costs and
available host memory after the KV archive. The startup log reports the net reduction in permanent VRAM.
The weights can stay on the card until other allocations need the space. A fully resident load stays resident.
If RAM cannot hold a pair of checkpoints, an ATX text request can still continue from the last confirmed
prompt chunk after cancellation. An immediate repeat can reuse its live prompt when the generated suffix
still fits the ring margin. This is not a saved checkpoint: switching conversations or overwriting the
ring can require a full reread.
The cache can skip a large projection and fit a smaller one. Growth can return part of the cache without reloading
all remaining projections. The engine does not lower the requested context or desktop reserve to hold more weights.

On a single streamed PAIR1 or all-ATX slot, a fresh text prompt can share its last weight pass with the first decode row.
ATX keeps the FP32 prompt inputs separate from the BF16 decode input, including when the sliding window wraps.
That row still uses decode math, and the turn checkpoint still ends before it. Images, partial resumes, active
neighbours, scoring and constrained requests retain separate passes. Compare **time to first token** and full request
time, not the first decode timer alone. When several slots are already running, they share the available target
rows and weight transfers without waiting to form a larger group.
For long text on one GPU, spare prompt-cache entries can keep the prefix before the last question and, if space
allows, a midpoint for edits. The end of the turn takes priority. `--prompt-cache 1` keeps only the turn.
A short rewind within a slot also reuses the part of the drafter's context that is still in its rings. A slot restored
from host memory rebuilds its draft context from the next input; it never borrows another conversation's drafts.

The running slots decode together in batch windows of up to 64 rows, which read the weights once. A request's tokens and
log probabilities are the same alone and batched, drafted or not (greedy). Below 16 running slots each slot drafts into
its share of the window's rows, and the slots' drafter blocks run together in passes of four; from 16 slots a round takes
one row a slot without drafts, which is faster there, and those rounds skip the drafter's view of the rows: once fewer
slots run, a slot's drafter reads its context from its first drafted round on.

## Drafter

A checkpoint pack converted with `--drafter` carries Meta's DFlash 2 drafter (`dflash.*`, 1.74 GiB):
five layers that read the target's hidden rows at layers 1, 13, 25, 37 and 49 and draft a block of 16 tokens in one
pass. `--spec 16` is the default with such a pack (`--spec 0` decodes plainly); a window checks the drafts against the target,
so greedy output is the target's token for token. On a single GPU with PAIR1 or NVFP4 weights, `--spec 17` through
`--spec 32` allow more target rows per pass. A lone slot can check more branches from the same 15 neural
prediction positions, or verify a matching continuation from history (up to 31 proposed tokens at width 32).
This is not a 32-token neural block. Wider checks use extra scratch and KV space and do not always run faster.
On a streamed target, a single ambiguous repeat need not replace the neural block. When there is room, an indexed
continuation can extend a branch of the proposal tree. Only tokens confirmed along the sampler's chosen path survive.
`--suffix-draft 0` disables history lookup. Each proposed token still has to match the target's pick.

## Measuring streaming

For a diagnostic run of the native worker (`bin/basalt --serve --model PACK ...`), add `--profile --draft-log FILE`.
`FILE.jsonl` records prompt chunks, the first pick and subsequent windows. Check request footers, `dropped_layers`
and `dense.dropped` before using the timings. When a final asynchronous commit has not finished at trace flush,
`dense.pending` counts the unresolved intervals and their durations are null, not charged to the next request.
`accepted` counts matches before the output limit; `used_matches`
excludes the unused tail. `kept` counts KV rows, not output tokens. `dense.h2d_B` counts actual projection transfers,
including cache fills. Resident and cached bytes count logical reads, not memory-controller samples. CUDA transfer and
compute intervals overlap; do not add their durations to wall time. The proposed width in the trace is diagnostic
only; zero means there were not enough comparable timings. Omit profiling when comparing throughput.

## Images and video

`--vision dynamic` (the only mode) reads pictures and video with the release's vision tower (a 50-layer ViT: its attention and
second MLP products MXFP8 as released, the first MLP's NVFP4 codes widened to BF16 on the card), on the main card. The tower's weights stay in page-locked RAM and
stream in two layers at a time while a request's pictures are encoded, into the prompt path's buffers and the room the
model keeps free beside its caches, so the tower holds no VRAM between requests. What staging its kernels leaves on the
card comes out of the card's spare (at most half of it), so `--gpu-plan` and the start size the same context. Pictures
are sized and cut as Meta's processor does (cells of 56 pixels); a video is sampled at 2 frames a second (at most 600), each two-frame group one picture
with its time in the prompt, each 2 x 2 square of its patches averaged as the release's video compression ratio asks
([video](../running.md#video)).

## Several cards

`--gpu 0,1 --gpu-mode split` (up to 8 cards) divides the layers in order: each card holds its layers' weights and their
cells, the main card also the embedding, the head, sampling and the drafter. Without `--gpu-share` the main card takes every layer it has
room for at the context and the later cards the rest, so a model that nearly fits one card keeps its decode speed there;
`--gpu-share` divides by the shares instead. See [several GPUs](../architecture/multi-gpu.md) for placement options.

With two cards without peer access, the first GPU can start the next prompt chunk while the second finishes the previous one.
Short prompts, image rows and prompts ending inside a decode window use serial hand-offs. Both cards must have room for their
own weights and caches. This mode does not turn a single card into a split or speed up single-token generation.

To check a converted pack on two GPUs without P2P, build `museglimmer_split_pipeline_test` with `BUILD_TESTING=ON`, set
`BASALT_MUSEGLIMMER_PACK` to the `.basalt` path, and run `ctest --test-dir build -R '^museglimmer_split_pipeline$' -V`.
The test compares greedy tokens and logits against serial chunks at the same cut, cancels a read, then reuses a prefix.
It runs without speculation and also with DFlash 2 if bundled. A skip is not a two-card validation.

## Chat

The dialect (`serve/models/museglimmer.py`) renders the checkpoint's template, its `Current date` line included, except that
`<|`, `<image>` and `<video>` inside a text stay as written (the template puts a space in them). A reply
is addressed: `<|start|>assistant to=self<|message|>` holds reasoning, `to=user` the answer, `to=commentary` an update,
and `to=NAME` a call of tool NAME written as `<atem:function_calls>`, `<atem:invoke name="...">` and
`<atem:parameter name="...">` blocks; the parser turns them into JSON arguments, a parameter the tool's schema types as
other than a string read as JSON. The schema of a `json_schema` response format is stated in the system message, as the template
writes it. Reasoning effort `low`, `medium`, `high` and `xhigh` (8, 32, 256 and 512 in the template); `max`
is `xhigh`, `none` and `minimal` are `low`, and a number picks the nearest.

A JSON response format holds the answer's message: the model reasons before it as always, with tools offered it may call one
instead, and an update it writes first is returned with the reasoning, so the content is the JSON value alone.

The server uses its local date on each render by default. To keep the same prompt prefix across midnight, send
`"chat_template_kwargs": {"current_date": "2026-01-02"}` with the conversation's start date on each request to
`/v1/chat/completions` or `/apply-template`. An omitted or null date uses the server clock. A supplied date must be
a calendar date in `YYYY-MM-DD` form. The server stores no date between turns. If the conversation crosses midnight,
include the new date in a later message when the answer depends on it.

## Quality

Against Meta's BF16 model over [quality suite v2](../precision/quality-suite.md) (417 conversations, 322,164 assistant
rows, `--kv int8`, decode): mean KLD 0.0493, top-1 agreement 93.09% (`--kv nvfp4`: 0.0538, 92.74%); the prompt path's rows and the per-kind numbers are on
the [precision](../precision/museglimmer.md) page. An 8-bit pack of the BF16 model over the same rows: mean KLD 0.0084,
top-1 agreement 97.19%.

## Speed

`basalt-bench`, `--kv int8`, `--seed 1`, one RTX 5090 at 400 W, each row a cold engine (the mean of two runs). Decode, one
request at a time, tok/s (the fixtures are `conv`, `struct` and `prose`):

| Drafter | Conversation | Structured output | Prose |
| --- | ---: | ---: | ---: |
| off (`--spec 0`) | 91 | 89 | 90 |
| DFlash 2 (`--spec 16`, the default) | 292 | 999 | 199 |

The drafter's acceptance on the three: 22% of the drafts in conversation, 97% in structured output, 13% in prose, about 15
drafts a window.

Prompt read, tok/s (`-p`):

| Prompt | 2K | 4K | 8K | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tok/s | 9,637 | 11,715 | 10,964 | 10,268 | 9,154 | 7,409 | 5,295 |

Several requests at once (`--slots`, `tools/batch_identity.py`: each slot decodes 256 tokens of one of the three fixtures,
all slots together), tok/s of all of them; every slot's tokens are the ones it decodes alone:

| Requests | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| drafter on (`--spec 16`) | 236 | 388 | 476 | 635 | 921 | 1,276 | 1,545 |
| drafter off (`--spec 0`) | 90 | 176 | 336 | 620 | 985 | 1,277 | 1,433 |

The drafter pays most where its drafts are taken: structured output accepts nearly every draft, conversation about one in
five, prose about one in eight. From 8 requests on the drafter adds little: the two stay within 8% of each other.

### 8-bit and NVFP4 packs

The 8-bit pack beside the NVFP4 pack: `basalt-bench`, `--kv int8`, `--seed 1`, one RTX PRO 6000 at 600 W, each row a cold
engine. Decode, one request at a time, tok/s (the mean of two runs):

| Pack | Drafter | Conversation | Structured output | Prose |
| --- | --- | ---: | ---: | ---: |
| NVFP4 | off (`--spec 0`) | 99 | 97 | 99 |
| NVFP4 | DFlash 2 (`--spec 16`) | 292 | 1,128 | 235 |
| MXFP8 | off (`--spec 0`) | 53 | 52 | 53 |
| MXFP8 | DFlash 2 (`--spec 16`) | 178 | 638 | 127 |

A decode window reads 26.8 GiB of MXFP8 weights where the NVFP4 pack reads 14.6: 18.9 ms a window against 10.1 without
the drafter, 23.6 against 13.2 with it. The drafter's acceptance on the three fixtures is 22%, 97% and 13% with the 8-bit
pack and 19%, 97% and 14% with the NVFP4 pack.

Prompt read, tok/s (`-p`, one run):

| Pack | 2K | 4K | 8K | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 | 11,218 | 14,940 | 14,554 | 13,496 | 12,356 | 10,170 | 7,484 |
| MXFP8 | 5,443 | 6,271 | 6,220 | 6,063 | 5,823 | 5,283 | 4,452 |

## Not supported

- `--gpu-mode peer`: a dense model has no experts to lend; it runs split.
