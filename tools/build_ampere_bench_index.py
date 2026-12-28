#!/usr/bin/env python3
"""Validate an Ampere community benchmark directory and bundle runs into one JSON index (stdlib only).

    build_ampere_bench_index.py [--dir DIR] [--out FILE] [--dry-run] [--check]

Validates DIR with tools/check_benchmarks.py first; exits 1 on any schema, formatting, or duplicate-setup error.
Each entry in the output's "runs" list contains "id", "path", and all fields from its validated run file, sorted
deterministically by (model, id).
"""
import argparse
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import check_benchmarks  # noqa: E402

SCHEMA_VERSION = 1
DEFAULT_DIR = "docs/ampere-community"
DEFAULT_OUT = "docs/ampere-community/index.json"


def build_index(root):
    """Validate root and return (problems, index_dict)."""
    problems, rows = check_benchmarks.check_dir(root, fix=False)
    if problems:
        return problems, None

    preset_path = os.path.join(root, check_benchmarks.PRESET_FILE)
    preset_data = check_benchmarks.loads_strict(check_benchmarks.read_text(preset_path))

    entries = []
    for rel, row in rows:
        run_id = os.path.splitext(os.path.basename(rel))[0]
        ordered_row = check_benchmarks.ordered(row, check_benchmarks.ROW_ORDER)
        if isinstance(ordered_row.get("gpus"), list):
            ordered_row["gpus"] = [
                check_benchmarks.ordered(g, check_benchmarks.GPU_ORDER)
                for g in ordered_row["gpus"]
            ]
        entry = {"id": run_id, "path": rel}
        entry.update(ordered_row)
        entries.append(entry)

    entries.sort(key=lambda e: (e.get("model", ""), e["id"]))
    index = {
        "schema_version": SCHEMA_VERSION,
        "preset": preset_data["preset"],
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
    parser.add_argument("--dry-run", action="store_true", help="validate and build in memory without writing")
    parser.add_argument("--check", action="store_true", help="exit 1 if --out does not match the freshly built index")
    args = parser.parse_args(argv)

    if args.dry_run and args.check:
        print("error: --dry-run and --check cannot be combined", file=sys.stderr)
        return 2

    problems, index = build_index(args.dir)
    if problems:
        for p in problems:
            print(f"{args.dir}/{p}")
        return 1

    text = render_index(index)
    if args.dry_run:
        print(f"{args.dir}: index ok ({len(index['runs'])} runs)")
        return 0

    if args.check:
        try:
            existing = check_benchmarks.read_text(args.out)
        except OSError as e:
            print(f"{args.out}: {e}")
            return 1
        if existing != text:
            print(
                f"{args.out}: out of date; run: python3 tools/build_ampere_bench_index.py --dir {args.dir} --out {args.out}"
            )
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
