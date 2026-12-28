#!/usr/bin/env python3
"""Unit tests for tools/build_ampere_bench_index.py (stdlib only)."""
import json
import os
import sys
import tempfile
import unittest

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


if __name__ == "__main__":
    unittest.main()
