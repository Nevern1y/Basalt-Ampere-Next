#!/usr/bin/env python3
"""Validate an Ampere community benchmark directory and bundle runs into one JSON index (stdlib only).

    build_ampere_bench_index.py [--dir DIR] [--out FILE] [--release-tags REMOTE] [--history GIT_DIR]
                                [--dry-run] [--check]
    build_ampere_bench_index.py --reference-blackwell UPSTREAM_DIR --ampere-dir DIR --out FILE

Validates DIR with tools/check_benchmarks.py first; exits 1 on any schema, formatting, or duplicate-setup error.
Each entry in the output's "runs" list contains "id", "path", and all fields from its validated run file, sorted
deterministically by (model, id).

With --release-tags REMOTE, the release tags of REMOTE (`git ls-remote --tags`) name the engine of each run: a run
whose commit is a release tag's commit gets "release" (for example "v0.12.0-ampere.2"), and the index gets
"release_tags": true so the page can tell an untagged commit from an index built without tags. When git or the
remote cannot be reached, the index is built without release names and a warning is printed.

With --history GIT_DIR (a checkout that holds DIR, with its full history), the index also gets the earlier versions
of each run file: see add_history(). When git cannot read the history, the index is built without them and a warning
is printed.

In --reference-blackwell mode, extracts a deduplicated set of recent single-GPU Blackwell (sm_120) reference runs
from UPSTREAM_DIR (docs/community) for models present in AMPERE_DIR, keeping the newest/fastest run per
(model, quant, gpu) for optional side-by-side generation comparison on the benchmark page.
"""
import argparse
import json
import os
import re
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import check_benchmarks  # noqa: E402

SCHEMA_VERSION = 1
DEFAULT_DIR = "docs/ampere-community"
DEFAULT_OUT = "docs/ampere-community/index.json"
MIN_BLACKWELL_VERSION = (0, 11, 0)
RELEASE_TAG_RE = re.compile(r"^v?\d+\.\d+\.\d+")  # release-like tag names only (not "nightly" and the like)
LS_REMOTE_RE = re.compile(r"^([0-9a-f]{40}(?:[0-9a-f]{24})?)\s+refs/tags/(\S+?)(\^\{\})?$")  # SHA-1 or SHA-256
COMMIT_RE = re.compile(r"^[0-9a-f]{7,64}$")
BLACKWELL_GPU_RE = re.compile(r"\b(?:RTX\s+50\d{2}|RTX\s+PRO\s+\d+\s+Blackwell|GB10)\b", re.IGNORECASE)


def _format_entry(rel, row):
    run_id = os.path.splitext(os.path.basename(rel))[0]
    ordered_row = check_benchmarks.ordered(row, check_benchmarks.ROW_ORDER)
    if isinstance(ordered_row.get("gpus"), list):
        ordered_row["gpus"] = [
            check_benchmarks.ordered(g, check_benchmarks.GPU_ORDER)
            for g in ordered_row["gpus"]
        ]
    entry = {"id": run_id, "path": rel}
    entry.update(ordered_row)
    return entry


def _version_tuple(version_str):
    m = re.match(r"^v?(\d+)\.(\d+)\.(\d+)", str(version_str or "").strip())
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else (0, 0, 0)


def _natural_key(name):
    """Sort key that orders numbers by value: v0.12.0-ampere.10 after v0.12.0-ampere.9."""
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.findall(r"\d+|\D+", name)]


def parse_ls_remote(text):
    """`git ls-remote --tags` output -> {full commit sha: [release tag names]}.

    An annotated tag is listed twice: the tag object, and (with ^{}) the commit it points at; the commit is the
    one kept. A lightweight tag is listed once, with its commit. Tags that are not release-like are left out."""
    direct, peeled = {}, {}
    for line in text.splitlines():
        m = LS_REMOTE_RE.match(line.strip())
        if not m:
            continue
        sha, name, peel = m.groups()
        (peeled if peel else direct)[name] = sha
    commits = {}
    for name in sorted(direct, key=_natural_key):
        if RELEASE_TAG_RE.match(name):
            commits.setdefault(peeled.get(name, direct[name]), []).append(name)
    return commits


def release_tags(remote):
    """Release tags of remote, as parse_ls_remote gives them; None when git or the remote cannot be reached."""
    try:
        out = subprocess.run(
            ["git", "ls-remote", "--tags", remote],
            capture_output=True, text=True, timeout=60, check=True,
            env=dict(os.environ, GIT_TERMINAL_PROMPT="0"),
        ).stdout
    except (OSError, subprocess.SubprocessError) as e:
        print(f"warning: no release names: git ls-remote --tags {remote} failed ({e})", file=sys.stderr)
        return None
    return parse_ls_remote(out)


def release_of(commit, tags):
    """The newest release tag on the run's commit (a short or full sha), or None.

    None too for a value that is not a sha, or a short sha that is the start of more than one tagged commit."""
    c = str(commit or "").strip().lower()
    if not COMMIT_RE.match(c) or not tags:
        return None
    hits = [sha for sha in tags if sha.startswith(c)]
    if len(hits) != 1:
        return None
    return max(tags[hits[0]], key=_natural_key)


def build_index(root, tags=None):
    """Validate root and return (problems, index_dict). tags: from release_tags(), or None for no release names."""
    problems, rows = check_benchmarks.check_dir(root, fix=False)
    if problems:
        return problems, None

    preset_path = os.path.join(root, check_benchmarks.PRESET_FILE)
    preset_data = check_benchmarks.loads_strict(check_benchmarks.read_text(preset_path))

    entries = [_format_entry(rel, row) for rel, row in rows]
    if tags is not None:
        for e in entries:
            name = release_of(e.get("commit"), tags)
            if name:
                e["release"] = name
    entries.sort(key=lambda e: (e.get("model", ""), e["id"]))
    index = {
        "schema_version": SCHEMA_VERSION,
        "preset": preset_data["preset"],
        "runs": entries,
    }
    if tags is not None:
        index["release_tags"] = True
    return [], index


def _git(git_dir, *args):
    return subprocess.run(["git", "-C", git_dir, *args], capture_output=True, text=True, encoding="utf-8", check=True).stdout


def _engine_label(entry):
    """What tells two versions of one set-up apart: the release, else engine_version, else the commit."""
    return str(entry.get("release") or entry.get("engine_version") or entry.get("commit") or "")


def add_history(index, root, git_dir, tags=None):
    """Add the earlier versions of each run file to index, from the git history of HEAD in git_dir.

    A re-run of a set-up replaces its run file, so the file's history holds the earlier runs. For each engine label
    (_engine_label) other than the current run's, the newest version of the file becomes an entry of its own:
    "id": "<id>@<label>", "history": true, "history_of": the current run's id, "history_rank": 1 for the version just
    before the current run, 2 for the one before that, and "history_commit": the repository commit that holds it.
    The current run gets "pinned_id", the id it will have as an earlier version, so a link can keep naming it after the
    next re-run. The index gets "history": true. Returns False, with index unchanged, when git cannot read the history."""
    try:
        prefix = os.path.relpath(os.path.abspath(root), os.path.abspath(git_dir)).replace(os.sep, "/")
        if _git(git_dir, "rev-parse", "--is-shallow-repository").strip() == "true":
            print(f"warning: {git_dir} is a shallow clone: earlier versions before its first commit are missing", file=sys.stderr)
        earlier = []
        for e in index["runs"]:
            path = f"./{prefix}/{e['path']}"  # ./ : from git_dir, which can be below the repository's top
            seen = {_engine_label(e)}
            for commit in _git(git_dir, "log", "--format=%H", "HEAD", "--", path).split():
                try:
                    row = check_benchmarks.loads_strict(_git(git_dir, "show", f"{commit}:{path}"))
                    json.dumps(row, ensure_ascii=False, allow_nan=False).encode("utf-8")
                except (subprocess.CalledProcessError, ValueError):
                    continue  # the file was deleted in this commit, or holds something the index cannot (1e309, a lone surrogate)
                if not isinstance(row, dict):
                    continue
                h = _format_entry(e["path"], row)
                name = release_of(h.get("commit"), tags)
                if name:
                    h["release"] = name
                label = _engine_label(h)
                if not label or label in seen:
                    continue  # a newer version of the file already stands for this engine
                seen.add(label)
                h.update({"id": f"{e['id']}@{label}", "history": True, "history_of": e["id"],
                          "history_rank": len(seen) - 1, "history_commit": commit})
                earlier.append(h)
    except (OSError, ValueError, subprocess.SubprocessError) as err:
        print(f"warning: no earlier versions: cannot read the git history of {root} in {git_dir} ({err})", file=sys.stderr)
        return False
    for e in index["runs"]:
        e["pinned_id"] = f"{e['id']}@{_engine_label(e)}"
    index["runs"] += earlier  # in the order of their current runs, newest first
    index["history"] = True
    return True


def build_blackwell_reference_index(upstream_root, ampere_root, min_version=MIN_BLACKWELL_VERSION):
    """Extract deduplicated single-GPU Blackwell reference runs for models present in ampere_root."""
    amp_problems, amp_rows = check_benchmarks.check_dir(ampere_root, fix=False)
    if amp_problems:
        return amp_problems, None
    ampere_models = {row.get("model", "") for _, row in amp_rows if row.get("model")}

    runs_dir = os.path.join(upstream_root, "runs")
    preset_path = os.path.join(upstream_root, check_benchmarks.PRESET_FILE)
    preset_str = "basalt-bench --community"
    if os.path.exists(preset_path):
        preset_data = check_benchmarks.loads_strict(check_benchmarks.read_text(preset_path))
        preset_str = preset_data.get("preset", preset_str)

    best = {}
    if os.path.isdir(runs_dir):
        for dirpath, _, filenames in sorted(os.walk(runs_dir)):
            for fn in sorted(filenames):
                if not fn.endswith(".json"):
                    continue
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, upstream_root).replace(os.sep, "/")
                try:
                    row = check_benchmarks.loads_strict(check_benchmarks.read_text(full))
                except Exception:
                    continue
                if not isinstance(row, dict):
                    continue
                model = row.get("model", "")
                if ampere_models and model not in ampere_models:
                    continue
                ver = _version_tuple(row.get("engine_version"))
                if ver < min_version:
                    continue
                gpus = row.get("gpus")
                if not isinstance(gpus, list) or len(gpus) != 1:
                    continue
                gpu_name = str(gpus[0].get("name", ""))
                if not BLACKWELL_GPU_RE.search(gpu_name):
                    continue
                key = (model, row.get("quant", ""), gpu_name)
                score = (
                    ver,
                    float(row.get("decode_conv_tps") or row.get("decode_tps") or 0.0),
                    float(row.get("prefill_16k_tps") or 0.0),
                    str(row.get("date") or ""),
                    rel,
                )
                prev = best.get(key)
                if prev is None or score > prev[0]:
                    best[key] = (score, _format_entry(rel, row))

    entries = [item[1] for item in best.values()]
    entries.sort(key=lambda e: (e.get("model", ""), e["id"]))
    index = {
        "schema_version": SCHEMA_VERSION,
        "preset": preset_str,
        "runs": entries,
    }
    return [], index


def render_index(index):
    return json.dumps(index, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Validate community runs and bundle them into one JSON index."
    )
    parser.add_argument("--dir", default=DEFAULT_DIR, help=f"community directory (default: {DEFAULT_DIR})")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"output JSON file (default: {DEFAULT_OUT})")
    parser.add_argument(
        "--reference-blackwell",
        metavar="UPSTREAM_DIR",
        help="build a deduplicated Blackwell reference index from UPSTREAM_DIR matching models in --ampere-dir",
    )
    parser.add_argument(
        "--ampere-dir",
        default=DEFAULT_DIR,
        help=f"Ampere directory whose models filter --reference-blackwell (default: {DEFAULT_DIR})",
    )
    parser.add_argument(
        "--release-tags",
        metavar="REMOTE",
        help="name each run's engine by the release tag of REMOTE (a git remote or URL) on its commit",
    )
    parser.add_argument(
        "--history",
        metavar="GIT_DIR",
        help="add the earlier versions of each run file from the git history of GIT_DIR (a full clone that holds --dir)",
    )
    parser.add_argument("--dry-run", action="store_true", help="validate and build in memory without writing")
    parser.add_argument("--check", action="store_true", help="exit 1 if --out does not match the freshly built index")
    args = parser.parse_args(argv)

    if args.dry_run and args.check:
        print("error: --dry-run and --check cannot be combined", file=sys.stderr)
        return 2

    if args.reference_blackwell and args.release_tags:
        print("error: --release-tags applies to --dir only, not to --reference-blackwell", file=sys.stderr)
        return 2

    if args.reference_blackwell and args.history:
        print("error: --history applies to --dir only, not to --reference-blackwell", file=sys.stderr)
        return 2

    if args.reference_blackwell:
        problems, index = build_blackwell_reference_index(args.reference_blackwell, args.ampere_dir)
        label = args.reference_blackwell
    else:
        tags = release_tags(args.release_tags) if args.release_tags else None
        problems, index = build_index(args.dir, tags)
        if index is not None and args.history:
            add_history(index, args.dir, args.history, tags)
        label = args.dir

    if problems:
        for p in problems:
            print(f"{label}/{p}")
        return 1

    text = render_index(index)
    if args.dry_run:
        print(f"{label}: index ok ({len(index['runs'])} runs)")
        return 0

    if args.check:
        try:
            existing = check_benchmarks.read_text(args.out)
        except OSError as e:
            print(f"{args.out}: {e}")
            return 1
        if existing != text:
            if args.reference_blackwell:
                source = f"--reference-blackwell {args.reference_blackwell} --ampere-dir {args.ampere_dir}"
            else:
                source = f"--dir {args.dir}" + (f" --release-tags {args.release_tags}" if args.release_tags else "")
                source += f" --history {args.history}" if args.history else ""
            print(f"{args.out}: out of date; run: python3 tools/build_ampere_bench_index.py {source} --out {args.out}")
            return 1
        print(f"{args.out}: up to date ({len(index['runs'])} runs)")
        return 0

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    check_benchmarks.write_text(args.out, text)
    print(f"wrote {args.out} ({len(index['runs'])} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
