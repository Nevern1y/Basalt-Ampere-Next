# Benchmark page for Basalt-Ampere

An interactive page (search, filters, charts, sortable table, row details) for `basalt-bench` results on
Ampere GPUs. It reads two kinds of runs every time it opens; nothing is converted by hand:

- **community-1 runs** from `docs/ampere-community/` (made with `basalt-bench --community`, checked by CI).
  The page reads `docs/ampere-community/index.json`, which `tools/build_ampere_bench_index.py` builds.
- **Legacy rows** from the older tables in `docs/ampere-benchmarks.md`, measured with their own flags.
  They carry a **Legacy** badge, grey text, hollow dashed dots and striped bars in the charts, and a
  **Show legacy runs** box turns them off (`?legacy=0` in a link; `showLegacy` in the settings sets the default).

What the page does:

- Filters: GPU, engine, version, model, quant, drafter, contributor, free-text search, and the legacy box. The Version menu
  groups the releases under their main version: **All v0.12.0**, or one release. The lists are menus in the page's style; a hidden `<select>` under each keeps the value.
  Arrow keys, Home / End and typing the start of a name move in an open menu.
- **History** (`?history=`): a re-run of a set-up (same card, model, quant, contributor and host) replaces its run file, and the
  earlier versions come from the file's git history. **Latest run only** (the default), **Latest + previous** (`prev`) or
  **Full history** (`all`). With a main version picked under Version, History counts among that version's releases; one picked
  release shows as it is. Earlier versions are grey rows with hollow dots in the charts, and their details link to the run
  file at the commit that held it. **Compare all N versions of this set-up** in a row's details puts them side by side,
  oldest first (the newest 8 when there are more).
- The wide table: on a window too narrow for it, the left columns (Compare to Version, as many as fit in 70 % of the width)
  stay in place while the results scroll sideways, and a sideways bar stays at the bottom of the window while the table is in
  view. With the mouse over the table, the arrow keys, Page Up / Page Down and Home / End move it without a click.
- Measures: decode (chat / structured / prose / all three), prefill 16K / 64K (and 23K for legacy rows),
  draft acceptance, loaded size (legacy rows).
- Charts: the range of each model and quant across all runs (dots coloured by GPU), and the best run per GPU.
- Click a row (or its ▸ button, which also opens with Tab and Enter): for a community run its GPUs (VRAM, power limit, PCIe, host-to-card speed, clocks), CPU, RAM,
  OS, version and commit, engine arguments, acceptance and draft length, notes and a link to the run file;
  for a legacy row its section's hardware, command, flags and every column of the source table.
- Compare runs: tick **Compare** on up to 8 rows and they stand side by side above the table, one column per run:
  hardware, model and quant, engine and version, drafter, engine arguments or flags, and every result. The best result
  of each row is bold, each later run shows its difference in % against the first column, and settings that are the
  same for every run are grey. The address bar keeps the selection (`?cmp=`), so a comparison can be linked: a community
  run is named with its version (`<id>@v0.12.0-ampere.4`), so the link still shows that run after a re-run on a newer version; a legacy
  row's id comes from the whole row as written plus its section's set-up (version, hardware, command), so a link survives rows
  added above it, a row that is later changed drops out of the link instead of turning into another run, and only identical
  rows share an id (with a counter). A link that names a run twice shows it once. **Copy as Markdown table** gives the same table for an issue or a discussion.
- Repeat a run: every row's details have **⤓ Download set-up** and **Copy set-up**. Both give a Markdown how-to with a
  YAML block at the top (hardware, model and quant, engine version and commit, engine arguments or command, and the
  results), so a user or a coding agent can repeat the run on their own card and compare. For a community run it
  holds the `basalt-bench --community` steps; for a legacy row the section's command (and the drafter flag when
  the command does not name the row's drafter).
- Serve a run's settings: **⤓ Download Basalt config** gives a `basalt_config.json` (version 2) with the run's engine
  settings (for a community run the arguments the preset chose, such as `gpu`, `max-context`, `kv`; for a legacy row
  the benchmark's flags and the row's drafter) and comments: the `model` path to set to your own pack (runs do not
  record the pack file), which settings the run did not record, and the `doctor` and `serve` commands. Checked with
  `basalt doctor --config` on v0.11.0-ampere.4.
- One page per GPU: `…/bench/?gpu=RTX%203060` shows only that card. The "best per GPU" chart links to these pages, and
  **Clear filters** goes back to all GPUs.
- The Basalt theme: the page adopts the colours and type of the Basalt web console (`serve/web/app.css`) and
  basaltllm.com: basalt greys, the ember accent, Geist and Geist Mono, mono capital column heads. The console is dark
  only; the light mode keeps the same family with the deeper ember. The GPU colours of the charts stay the page's own,
  with darker shades in the light mode.
- Light and dark mode; the filters go into the address bar, so a view can be linked.

## Files

| File | What it is |
|---|---|
| `index.html` | The page. The settings block at the top is the only part to edit. |
| `bench-community.js` | Turns `index.json` entries (or run files) into rows. |
| `bench-md.js` | Reads the legacy Markdown tables into rows. |
| `vendor/d3.v7.9.0.min.js` | d3 for the charts (ISC licence, `vendor/LICENSE-d3.txt`). |
| `fonts/` | Geist and Geist Mono, copies of `serve/web/fonts` (SIL Open Font License 1.1, `fonts/OFL.txt`). Pages publishes only `docs/`, so the page carries its own copy. |

Both readers work in the browser and in Node.

## Publish it with GitHub Pages

`index.json` is not committed; it is built when the site is deployed, so a run's pull request only adds
its own file. A Pages workflow needs three steps after the checkout:

1. `python3 tools/build_ampere_bench_index.py --dir docs/ampere-community --out docs/ampere-community/index.json --release-tags origin --history .`
   (`--release-tags` names each run's engine by the release tag on its commit, for example `v0.12.0-ampere.2`; leave it out to show `engine_version` only;
   `--history` adds the earlier versions of each run file from the git history of that checkout, which must be a full clone: `fetch-depth: 0` in
   `actions/checkout`; leave it out for a page without the History filter)
2. Upload `docs/` as the Pages artifact (`actions/upload-pages-artifact`, `path: docs`).
3. Deploy it (`actions/deploy-pages`), with Settings → Pages → Source set to "GitHub Actions".

The page is then at `https://dunkman.github.io/Basalt-Ampere/bench/`.

Where the files come from:

- Community runs: `../ampere-community/index.json`. If that does not load (for example a copy of the
  page outside the Pages site), the page lists `docs/ampere-community/runs/` through the GitHub API and
  reads the run files from `raw.githubusercontent.com` (at most 400; the API allows 60 unsigned
  requests an hour, and the list is one of them).
- Legacy rows: `../ampere-benchmarks.md`, then the raw GitHub copy (on Pages, Jekyll turns `.md` files
  into HTML, so the raw copy is the one that loads there; with the Actions workflow above it is the file itself).

## How the community runs are read

Each entry of `index.json` (or run file) becomes one row: `gpus` gives the GPU label (`RTX 3060`,
`2× RTX 3090`, or `RTX 3090 + RTX 3080` for mixed cards) and the per-card details; `prefill_16k_tps`,
`prefill_64k_tps`, `decode_conv_tps`, `decode_struct_tps`, `decode_prose_tps`, `decode_tps` and the
`accept_*` / `draft_len_*` fields give the measures; the version is `release` (the release tag on the run's
commit, added by `--release-tags`; `engine_version (untagged)` for another commit in such an index), else
`engine_version` (or `commit`); `submitter`, `date`,
`kv`, `engine_args` and `notes` are shown as they are. The drafter is read from `--drafter` in
`engine_args`; the preset's own choice shows as empty. An entry with `history: true` is an earlier version of the run
`history_of`: `history_rank` counts back from the current run (1 = the one before it) and `history_commit` is the commit that
holds it; `pinned_id` on a current run is the id it gets once a re-run replaces it. Fields the page does not know are ignored.

## How the legacy Markdown is read

The file can stay as it is (its legacy banner and notes are skipped). The page follows its conventions:

- Each `## ` section is one set of runs. A section without a table (like "Submitting Your Ampere Run") is skipped.
- Hardware comes from the section heading and the text before its first table: GPU (`RTX 3090`,
  `RTX 3060`, `RTX A6000`, `A100`, …), `(24 GB`, power limit (`400 W`), `driver 595.112.07`, OS
  (Windows 11, Ubuntu, Linux…), CPU, `128 GiB RAM`, the engine tag (`v0.11.0-ampere.4`) and the
  `basalt-bench` command (in a ```sh block or inline code).
- Tables are matched by column heading: `Model / Pack`, `Quant`, `Engine`, `Loaded`, `16K Prefill`,
  `64K Prefill`, `Prefill (1K / 23K)`, `Prefill`, `conv Decode`, `struct Decode`, `prose Decode`,
  `Decode Avg`, `Warm Decode`, `Accept (conv / struct / prose)`, `Draft Len (…)`, `Contributor`,
  `GPU / Power Cap`, `Driver / CUDA`, `Setup`, `Vision`, `VRAM / RAM`. Other columns are kept and shown
  in the row details.
- A model cell like `**Qwen4-35B-A3B `NVFP4`** *(DFlash 2)*` gives the model, the quant (the part in
  backticks) and a note; the drafter (DFlash 2, MTP) is read from the note or the flags.
- Numbers like `2,916 t/s`, `**4,096 t/s**`, `~3,500–3,600 t/s` (middle of the range) and `—` (empty) are understood.

## Other pages from the same data

Anyone can host a page with only their own card by copying the files and setting in `index.html`
`gpu: 'RTX 3060'` and a title; `community.urls` can point at a raw or local copy of `index.json`, and
`legacy: []` leaves the old tables out.

## Licence

MIT licence, the same as Basalt-Ampere. d3 in `vendor/` keeps its own ISC licence.

```
Copyright (c) 2026 SVWebo (https://github.com/SVWebo)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
