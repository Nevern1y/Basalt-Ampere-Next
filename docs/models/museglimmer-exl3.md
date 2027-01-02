# Muse Glimmer 1.5 · Dense EXL3

The target and optional five-layer DFlash 2 checkpoint must match. The converter accepts a single model.safetensors or a complete numbered shard set per directory, not both. The BF16 token table is read through a read-only mapping. Only assistant block projections use signed INT8; target, FC, selector and shared head do not.

    python tools/convert/convert.py --exl3 ORA --drafter DRAFT --out ora.basalt --dry-run
    python tools/convert/convert.py --exl3 ORA --drafter DRAFT --out ora.basalt
    python tools/convert/convert.py --exl3 ORA --drafter DRAFT --verify ora.basalt
    python launch.py --model ora.basalt --spec 16 --kv fp16 --plan --json

Omit --drafter for a target-only conversion. Use --spec 0 as the control. The adaptive verifier can keep eight rather than sixteen nodes. Stochastic sibling rejection uses the conditional proposal; fixed-seed requests retain the native deterministic path. No approximate acceptance threshold is exposed.

On the examined Ora 1.9 Compact pack, 712 tensors and seven section digests matched the two source checkpoints. The variant name “439 MiB” is not the complete assistant allocation: dflash.* has 900,004,864 bytes of payload. The token table has 2,689,662,976 bytes. On a tight device the planner can map selector tables or stage aligned FFN prefixes; this costs bandwidth. Do not infer zero PCIe traffic from a successful fit.

For long contexts, --kv compressed is opt-in and not numerically identical to FP16. Ora 1.9 bpw is a highly quantized target; check agentic coding and tool-call reliability against a higher precision pack. Exact speculative verification does not restore lost weight precision. GPU parity, long-context retrieval, throughput, graph replay and memory use on 10 GiB are pending.
