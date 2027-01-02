#!/usr/bin/env python3
"""Unit tests for tools/build_ampere_bench_index.py (stdlib only)."""
import json
import os
import sys
import subprocess
import tempfile
import unittest
from unittest import mock

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import build_ampere_bench_index  # noqa: E402
import check_benchmarks  # noqa: E402


def make_row(submitter="tester", model="Qwen4-35B-A3B", gpu_name="RTX 3090", vram=24, power=350):
    return {
        "submitter": submitter,
        "date": "2026-12-28",
        "commit": "75c1422bb",
        "engine_version": "0.11.0-ampere.4",
        "preset": "community-1",
        "model": model,
        "gpus": [
            {
                "name": gpu_name,
                "vram_gib": vram,
                "power_w": power,
                "pcie": "4.0 x16",
                "h2d_gbps": 24.5,
                "sm_mhz": 1860,
                "mem_mhz": 9751,
            }
        ],
        "ram_gib": 64,
        "cpu": "AMD Ryzen 9 5950X, 16 cores",
        "ram_gbps": 45.2,
        "os": "Linux",
        "quant": "NVFP4",
        "kv": "int8",
        "prefill_16k_tps": 8800.0,
        "prefill_64k_tps": 7200.0,
        "decode_tps": 250.0,
        "decode_conv_tps": 265.0,
        "decode_struct_tps": 546.0,
        "decode_prose_tps": 209.0,
        "accept_conv_pct": 64.6,
        "accept_struct_pct": 94.0,
        "accept_prose_pct": 58.8,
        "draft_len_conv": 2.5,
        "draft_len_struct": 6.8,
        "draft_len_prose": 1.5,
        "engine_args": "--gpu 0 --max-context 65600 --kv int8",
    }


def write_community_dir(root, rows):
    os.makedirs(os.path.join(root, "runs"), exist_ok=True)
    check_benchmarks.write_text(
        os.path.join(root, "preset.json"),
        check_benchmarks.canonical_preset("basalt-bench --community"),
    )
    for row in rows:
        rel = check_benchmarks.run_path(row)
        full = os.path.join(root, "runs", rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        check_benchmarks.write_text(full, check_benchmarks.canonical_row(row))


class BuildAmpereBenchIndexTest(unittest.TestCase):
    def test_empty_runs_dir_succeeds(self):
        with tempfile.TemporaryDirectory() as td:
            write_community_dir(td, [])
            problems, index = build_ampere_bench_index.build_index(td)
            self.assertEqual(problems, [])
            self.assertEqual(index["schema_version"], 1)
            self.assertEqual(index["preset"], "basalt-bench --community")
            self.assertEqual(index["runs"], [])

    def test_valid_runs_sorted_and_check_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            r1 = make_row(submitter="alice", model="Qwen4-35B-A3B", gpu_name="RTX 3060", vram=12, power=170)
            r2 = make_row(submitter="bob", model="Mistral-5-Nano", gpu_name="RTX 3090", vram=24, power=400)
            write_community_dir(td, [r1, r2])

            out_path = os.path.join(td, "index.json")
            rc = build_ampere_bench_index.main(["--dir", td, "--out", out_path])
            self.assertEqual(rc, 0)
            self.assertEqual(build_ampere_bench_index.main(["--dir", td, "--out", out_path, "--check"]), 0)

            data = json.loads(check_benchmarks.read_text(out_path))
            self.assertEqual([e["model"] for e in data["runs"]], ["Mistral-5-Nano", "Qwen4-35B-A3B"])
            self.assertEqual(data["runs"][0]["id"], check_benchmarks.row_id(r2))
            self.assertEqual(data["runs"][0]["path"], "runs/" + check_benchmarks.run_path(r2))
            self.assertEqual(data["runs"][1]["gpus"][0]["name"], "RTX 3060")

            # Tampering with output makes --check fail
            check_benchmarks.write_text(out_path, "{}\n")
            self.assertEqual(build_ampere_bench_index.main(["--dir", td, "--out", out_path, "--check"]), 1)

    def test_invalid_row_fails_build(self):
        with tempfile.TemporaryDirectory() as td:
            bad = make_row(submitter="YOUR_NAME")
            write_community_dir(td, [bad])
            problems, index = build_ampere_bench_index.build_index(td)
            self.assertTrue(problems)
            self.assertIsNone(index)

    def test_blackwell_reference_filters_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as td:
            amp = os.path.join(td, "amp")
            up = os.path.join(td, "up")
            write_community_dir(amp, [make_row(submitter="alice", model="Qwen4-35B-A3B", gpu_name="RTX 3090")])

            bw_old = make_row(submitter="u1", model="Qwen4-35B-A3B", gpu_name="RTX 5090", vram=32, power=575)
            bw_old["engine_version"] = "0.10.0"
            bw_v11 = make_row(submitter="u2", model="Qwen4-35B-A3B", gpu_name="RTX 5090", vram=32, power=575)
            bw_v11["engine_version"] = "0.11.0"
            bw_v11["decode_conv_tps"] = 420.0
            bw_v12 = make_row(submitter="u3", model="Qwen4-35B-A3B", gpu_name="RTX 5090", vram=32, power=575)
            bw_v12["engine_version"] = "0.12.0"
            bw_v12["decode_conv_tps"] = 450.0
            other_model = make_row(submitter="u4", model="Inkling-2-Mini", gpu_name="RTX 5090", vram=32, power=575)
            other_model["engine_version"] = "0.12.0"
            non_bw = make_row(submitter="u5", model="Qwen4-35B-A3B", gpu_name="RTX 3090", vram=24, power=350)
            non_bw["engine_version"] = "0.12.0"
            write_community_dir(up, [bw_old, bw_v11, bw_v12, other_model, non_bw])

            problems, index = build_ampere_bench_index.build_blackwell_reference_index(up, amp)
            self.assertEqual(problems, [])
            self.assertEqual(len(index["runs"]), 1)
            self.assertEqual(index["runs"][0]["submitter"], "u3")
            self.assertEqual(index["runs"][0]["engine_version"], "0.12.0")


SHA_A = "f87b2c9bad" + "0" * 30   # tagged commit of an annotated tag
SHA_B = "f81bbd5e3f" + "1" * 30   # tagged commit of a lightweight tag
SHA_C = "f87b2c9bad" + "2" * 30   # shares SHA_A's first 10 characters
LS_REMOTE = "\n".join([
    "2b9f7302c5" + "3" * 30 + "\trefs/tags/v0.12.0-ampere.2",
    SHA_A + "\trefs/tags/v0.12.0-ampere.2^{}",
    SHA_B + "\trefs/tags/v0.11.0-ampere.4",
    "aaaaaaaaaa" + "4" * 30 + "\trefs/tags/nightly",
    "not a line",
    "",
])


class ReleaseTagsTest(unittest.TestCase):
    def test_parse_ls_remote_peels_annotated_tags_and_skips_non_releases(self):
        tags = build_ampere_bench_index.parse_ls_remote(LS_REMOTE)
        self.assertEqual(tags, {SHA_A: ["v0.12.0-ampere.2"], SHA_B: ["v0.11.0-ampere.4"]})

    def test_parse_ls_remote_takes_sha256_and_crlf(self):
        sha = "ab" * 32
        tags = build_ampere_bench_index.parse_ls_remote(sha + "\trefs/tags/v1.0.0\r\n")
        self.assertEqual(tags, {sha: ["v1.0.0"]})
        self.assertEqual(build_ampere_bench_index.release_of(sha[:10], tags), "v1.0.0")

    def test_release_of_matches_short_and_full_shas(self):
        tags = build_ampere_bench_index.parse_ls_remote(LS_REMOTE)
        self.assertEqual(build_ampere_bench_index.release_of("f87b2c9bad", tags), "v0.12.0-ampere.2")
        self.assertEqual(build_ampere_bench_index.release_of(" F81BBD5E3F ", tags), "v0.11.0-ampere.4")
        self.assertEqual(build_ampere_bench_index.release_of(SHA_B, tags), "v0.11.0-ampere.4")

    def test_release_of_refuses_unknown_short_bad_and_ambiguous(self):
        tags = build_ampere_bench_index.parse_ls_remote(LS_REMOTE)
        for commit in ("8ca7e09169", "f87b2c", "", None, "zzzzzzzzzz", "f87b2c9bad-dirty"):
            self.assertIsNone(build_ampere_bench_index.release_of(commit, tags), commit)
        self.assertIsNone(build_ampere_bench_index.release_of("f87b2c9bad", {}))
        both = dict(tags, **{SHA_C: ["v9.9.9"]})
        self.assertIsNone(build_ampere_bench_index.release_of("f87b2c9bad", both))
        self.assertEqual(build_ampere_bench_index.release_of(SHA_C, both), "v9.9.9")

    def test_release_of_picks_the_newest_tag_on_one_commit(self):
        tags = {SHA_A: ["v0.12.0-ampere.9", "v0.12.0-ampere.10", "v0.12.0-ampere.2"]}
        self.assertEqual(build_ampere_bench_index.release_of("f87b2c9bad", tags), "v0.12.0-ampere.10")

    def test_build_index_adds_release_and_marks_the_index(self):
        with tempfile.TemporaryDirectory() as td:
            tagged = make_row(submitter="alice")
            tagged["commit"] = "f87b2c9bad"
            untagged = make_row(submitter="bob")
            untagged["commit"] = "8ca7e09169"
            write_community_dir(td, [tagged, untagged])
            tags = build_ampere_bench_index.parse_ls_remote(LS_REMOTE)
            problems, index = build_ampere_bench_index.build_index(td, tags)
            self.assertEqual(problems, [])
            self.assertIs(index["release_tags"], True)
            by = {e["submitter"]: e for e in index["runs"]}
            self.assertEqual(by["alice"]["release"], "v0.12.0-ampere.2")
            self.assertNotIn("release", by["bob"])
            problems, plain = build_ampere_bench_index.build_index(td)
            self.assertNotIn("release_tags", plain)
            self.assertFalse(any("release" in e for e in plain["runs"]))

    def test_main_builds_without_names_when_git_fails(self):
        with tempfile.TemporaryDirectory() as td:
            write_community_dir(td, [make_row()])
            out_path = os.path.join(td, "index.json")
            err = subprocess.CalledProcessError(128, ["git"])
            with mock.patch.object(build_ampere_bench_index.subprocess, "run", side_effect=err), \
                    mock.patch("sys.stderr"):
                rc = build_ampere_bench_index.main(["--dir", td, "--out", out_path, "--release-tags", "origin"])
            self.assertEqual(rc, 0)
            data = json.loads(check_benchmarks.read_text(out_path))
            self.assertNotIn("release_tags", data)

    def test_main_uses_ls_remote_output(self):
        with tempfile.TemporaryDirectory() as td:
            row = make_row()
            row["commit"] = "f81bbd5e3f"
            write_community_dir(td, [row])
            out_path = os.path.join(td, "index.json")
            done = subprocess.CompletedProcess(["git"], 0, stdout=LS_REMOTE, stderr="")
            with mock.patch.object(build_ampere_bench_index.subprocess, "run", return_value=done) as run:
                rc = build_ampere_bench_index.main(["--dir", td, "--out", out_path, "--release-tags", "origin"])
            self.assertEqual(rc, 0)
            self.assertEqual(run.call_args[0][0], ["git", "ls-remote", "--tags", "origin"])
            data = json.loads(check_benchmarks.read_text(out_path))
            self.assertIs(data["release_tags"], True)
            self.assertEqual(data["runs"][0]["release"], "v0.11.0-ampere.4")

    def test_check_repair_command_keeps_release_tags(self):
        with tempfile.TemporaryDirectory() as td:
            row = make_row()
            row["commit"] = "f81bbd5e3f"
            write_community_dir(td, [row])
            out_path = os.path.join(td, "index.json")
            self.assertEqual(build_ampere_bench_index.main(["--dir", td, "--out", out_path]), 0)  # built without tags
            done = subprocess.CompletedProcess(["git"], 0, stdout=LS_REMOTE, stderr="")
            with mock.patch.object(build_ampere_bench_index.subprocess, "run", return_value=done), \
                    mock.patch("builtins.print") as out:
                rc = build_ampere_bench_index.main(["--dir", td, "--out", out_path, "--release-tags", "origin", "--check"])
            self.assertEqual(rc, 1)
            self.assertIn(f"--dir {td} --release-tags origin --out {out_path}", out.call_args[0][0])

    def test_release_tags_refused_with_reference_blackwell(self):
        with mock.patch("sys.stderr"):
            rc = build_ampere_bench_index.main(["--reference-blackwell", "x", "--release-tags", "origin", "--dry-run"])
        self.assertEqual(rc, 2)


def git(repo, *args):
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
               GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.com")
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=True, env=env).stdout.strip()


class HistoryTest(unittest.TestCase):
    TAGS = {SHA_A: ["v0.12.0-ampere.2"], SHA_B: ["v0.11.0-ampere.4"]}

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.repo = td.name
        self.dir = os.path.join(self.repo, "docs", "community")
        git(self.repo, "init", "-q")

    def commit(self, *rows):
        write_community_dir(self.dir, rows)
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "--allow-empty", "-m", "runs")
        return git(self.repo, "rev-parse", "HEAD")

    def row(self, commit, tps, version="0.12.0", **kw):
        return dict(make_row(**kw), commit=commit, decode_conv_tps=tps, engine_version=version)

    def index(self, tags=TAGS, git_dir=None):
        problems, index = build_ampere_bench_index.build_index(self.dir, tags)
        self.assertEqual(problems, [])
        self.ok = build_ampere_bench_index.add_history(index, self.dir, git_dir or self.repo, tags)
        return index

    def test_last_version_of_each_earlier_release_newest_first(self):
        self.commit(self.row(SHA_B[:10], 100.0, "0.11.0"))
        rerun = self.commit(self.row(SHA_B[:10], 110.0, "0.11.0"))  # same release again: only this one is kept
        second = self.commit(self.row(SHA_A[:10], 120.0))
        self.commit(self.row("8ca7e09169", 130.0))
        index = self.index()
        self.assertIs(index["history"], True)
        cur, h1, h2 = index["runs"]
        self.assertNotIn("history", cur)
        self.assertEqual(cur["pinned_id"], cur["id"] + "@0.12.0")
        self.assertEqual([h["id"] for h in (h1, h2)], [cur["id"] + "@v0.12.0-ampere.2", cur["id"] + "@v0.11.0-ampere.4"])
        self.assertEqual([h["history_rank"] for h in (h1, h2)], [1, 2])
        self.assertEqual([h["history_commit"] for h in (h1, h2)], [second, rerun])
        self.assertEqual([h["decode_conv_tps"] for h in (h1, h2)], [120.0, 110.0])
        for h in (h1, h2):
            self.assertIs(h["history"], True)
            self.assertEqual((h["history_of"], h["path"]), (cur["id"], cur["path"]))

    def test_rerun_on_the_current_release_is_not_an_earlier_version(self):
        self.commit(self.row(SHA_A[:10], 100.0))
        self.commit(self.row(SHA_A[:10], 101.0))
        index = self.index()
        self.assertEqual([e["decode_conv_tps"] for e in index["runs"]], [101.0])
        self.assertIs(index["history"], True)

    def test_without_tags_each_engine_version_counts_once(self):
        self.commit(self.row(SHA_B[:10], 100.0, "0.11.0"))
        self.commit(self.row(SHA_A[:10], 110.0))
        self.commit(self.row("8ca7e09169", 120.0))
        index = self.index(tags=None)
        self.assertEqual([e["decode_conv_tps"] for e in index["runs"]], [120.0, 100.0])
        self.assertTrue(index["runs"][1]["id"].endswith("@0.11.0"))

    def test_deleted_and_broken_versions_are_skipped(self):
        row = self.row(SHA_B[:10], 100.0, "0.11.0")
        self.commit(row)
        path = os.path.join(self.dir, "runs", check_benchmarks.run_path(row))
        for broken in ("{not json", "[]", '{"decode_conv_tps": NaN}', '{"decode_conv_tps": 1e309, "commit": "a"}',
                       '{"submitter": "\\ud800", "commit": "b"}'):
            check_benchmarks.write_text(path, broken)
            git(self.repo, "commit", "-qam", "broken")
        os.remove(path)
        git(self.repo, "commit", "-qam", "deleted")
        self.commit(self.row(SHA_A[:10], 120.0))
        index = self.index()
        self.assertEqual([e["decode_conv_tps"] for e in index["runs"]], [120.0, 100.0])
        build_ampere_bench_index.render_index(index).encode("utf-8")

    def test_runs_keep_their_own_history_and_non_ascii_text(self):
        self.commit(self.row(SHA_B[:10], 100.0, "0.11.0", submitter="alice"), self.row(SHA_B[:10], 200.0, "0.11.0", submitter="Zoë"))
        self.commit(self.row(SHA_A[:10], 210.0, submitter="Zoë"))
        index = self.index()
        self.assertEqual([(e["submitter"], e["decode_conv_tps"]) for e in index["runs"] if e.get("history")], [("Zoë", 200.0)])

    def test_git_dir_below_the_top_of_the_repository(self):
        self.commit(self.row(SHA_B[:10], 100.0, "0.11.0"))
        self.commit(self.row(SHA_A[:10], 120.0))
        self.assertEqual(len(self.index(git_dir=os.path.join(self.repo, "docs"))["runs"]), 2)

    def test_shallow_clone_warns(self):
        self.commit(self.row(SHA_B[:10], 100.0, "0.11.0"))
        self.commit(self.row(SHA_A[:10], 120.0))
        clone = os.path.join(self.repo, "clone")
        git(self.repo, "clone", "-q", "--depth", "1", "file://" + self.repo.replace(os.sep, "/"), clone)
        self.dir = os.path.join(clone, "docs", "community")
        with mock.patch("builtins.print") as out:
            index = self.index(git_dir=clone)
        self.assertIn("shallow clone", out.call_args[0][0])
        self.assertEqual(len(index["runs"]), 1)

    def test_no_repository_leaves_the_index_as_it_was(self):
        write_community_dir(self.dir, [self.row(SHA_A[:10], 120.0)])
        before = build_ampere_bench_index.build_index(self.dir, self.TAGS)[1]
        with mock.patch("sys.stderr"):  # no commit yet: HEAD does not exist
            index = self.index()
        self.assertIs(self.ok, False)
        self.assertEqual(index, before)

    def test_main_check_roundtrip_and_repair_command(self):
        self.commit(self.row(SHA_B[:10], 100.0, "0.11.0"))
        self.commit(self.row(SHA_A[:10], 120.0))
        out_path = os.path.join(self.repo, "index.json")
        base = ["--dir", self.dir, "--out", out_path]
        main = build_ampere_bench_index.main
        self.assertEqual(main(base + ["--history", self.repo]), 0)
        self.assertEqual(main(base + ["--history", self.repo, "--check"]), 0)
        self.assertEqual(main(base), 0)  # without --history: only current runs
        self.assertEqual(len(json.loads(check_benchmarks.read_text(out_path))["runs"]), 1)
        with mock.patch("builtins.print") as out:
            self.assertEqual(main(base + ["--history", self.repo, "--check"]), 1)
        self.assertIn(f"--dir {self.dir} --history {self.repo} --out {out_path}", out.call_args[0][0])

    def test_history_refused_with_reference_blackwell(self):
        with mock.patch("sys.stderr"):
            rc = build_ampere_bench_index.main(["--reference-blackwell", "x", "--history", ".", "--dry-run"])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
