# Basalt-Ampere Community Runs

Standardized community benchmarks for NVIDIA Ampere GPUs (`sm_86` — RTX 3060 / 3070 / 3080 / 3090, RTX A4000 / A5000 / A6000, etc. — and `sm_80` — A100 / A30).

Ampere runs live in their own folder (`docs/ampere-community/runs/`) separate from upstream `docs/community/runs/` so upstream syncs stay conflict-free, while reusing the exact same `basalt-bench --community` preset ([preset.json](ampere-community/preset.json)) and validator (`tools/check_benchmarks.py`).

## Add your run

1. Free the GPU(s) and stop any running Basalt server. Replace `PACK` with the path to your `.basalt` pack and `NAME` with your public handle (one word, no spaces, up to 40 characters). From the repository root, run:

   ```sh
   basalt-bench --community --model PACK --submitter NAME --community-dir docs/ampere-community
   ```

   To pick specific GPUs (using CUDA device indices), append `--gpu 0` for a single card, or `--gpu 0,1 --gpu-mode peer` / `split` / `tensor` for multi-GPU setups.

   `basalt-bench --community` runs the fixed `community-1` preset (cold 16K and 64K prefill plus `conv`, `struct`, and `prose` decode), refuses lossy flags and SSD spill, and automatically records your GPU(s), VRAM, enforced power limit, PCIe link, H2D bandwidth, peak SM/memory clocks, CPU, RAM size/bandwidth, OS, `engine_version`, `commit`, `quant`, `kv`, and `engine_args`.

   It writes one canonical JSON file at `docs/ampere-community/runs/<model-slug>/<id>.json`. Re-running the same setup updates that exact file in place and preserves any `notes` field.

2. Optionally add a short `notes` field (up to 200 characters) to the generated JSON file, then validate and format it:

   ```sh
   python3 tools/check_benchmarks.py --fix docs/ampere-community
   ```

3. Open a pull request against `ampere-sm86` containing only your generated `docs/ampere-community/runs/<model-slug>/<id>.json` file. The `ampere-benchmarks` CI workflow validates the schema, formatting, filename hash, and setup uniqueness automatically.

## Bundled index for web viewers

Static frontends (such as a GitHub Pages dashboard) can read a single bundled JSON index generated from all validated run files instead of fetching individual files or scraping Markdown:

```sh
python3 tools/build_ampere_bench_index.py --dir docs/ampere-community --out docs/ampere-community/index.json
```

Each entry in `runs` includes `id`, `path`, and every field from the validated run JSON file, sorted deterministically by `(model, id)`.

## When to use `docs/ampere-benchmarks.md` instead

`basalt-bench --community` intentionally rejects custom tuning flags (`--spec`, `--drafter`, `--ple-io`, `--max-context`, KV overrides) and SSD spill so rows stay strictly apples-to-apples. For `llama.cpp` comparisons, custom-flag experiments, or 1M-context / NVMe-offload tests, see [docs/ampere-benchmarks.md](ampere-benchmarks.md).
