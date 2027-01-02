# Basalt-Ada Reference Runs (sm_89)

This folder holds optional `basalt-bench --community` reference runs collected on NVIDIA Ada Lovelace (`sm_89`, RTX 40-series / RTX 6000 Ada) GPUs using [`Basalt-Ada`](https://github.com/KurrynDev13/Basalt-Ada), displayed on the Basalt-Ampere benchmark dashboard only when a viewer checks **Compare: Basalt-Ada (40-series)**.

It lives under `docs/ampere-community/ada-ref/` so it stays isolated from upstream `docs/community/` syncs and keeps the default dashboard view 100% Ampere.

## Adding an Ada reference run

Run `basalt-bench --community` from a `Basalt-Ada` build and point `--community-dir` here:

```sh
basalt-bench --community --model PACK.basalt --submitter YourName --community-dir docs/ampere-community/ada-ref
python3 tools/check_benchmarks.py --fix docs/ampere-community/ada-ref
```

Then open a pull request with the generated JSON file under `docs/ampere-community/ada-ref/runs/<model>/`.
