#!/usr/bin/env python3
"""Lists the fork's own code lines that an upstream sync did not keep.

    python3 tools/sync_audit.py FORK UPSTREAM [RESULT]      # the files, most lines lost first
    python3 tools/sync_audit.py FORK UPSTREAM [RESULT] --show PATH   # the lost lines of one file

FORK is the fork's tip before the sync, UPSTREAM the upstream revision merged in, RESULT the sync branch (HEAD when
left out). A merge that takes upstream's side of a file both had changed drops the fork's change without a conflict
and without a failing test. For every code file both sides changed since their merge base, this compares the lines
the fork had added with RESULT and prints the files where some are gone, with whether the file is now upstream's
byte for byte.

A listed file is a question, not a defect: upstream may carry the same change in other words, or the line may have
moved to another file. Each one is read and answered before the sync merges (AGENTS.md, "Upstream syncs"). Reads the
repository only; always exits 0.
"""
import argparse
import subprocess

CODE = ("src/", "include/", "cmake/", "serve/", "tools/", "tests/")
NOT_CODE = ("//", "#", "*", "/*", '"""')   # a line that starts so is a comment or a directive
MIN_CHARS = 24                             # shorter lines (braces, returns) match by chance


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


def fork_lines(base, fork, path):
    out = git("diff", "-U0", base, fork, "--", path).split("\n")
    added = [l[1:].strip() for l in out if l.startswith("+") and not l.startswith("+++")]
    return [l for l in added if len(l) >= MIN_CHARS and not l.startswith(NOT_CODE)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("fork")
    ap.add_argument("upstream")
    ap.add_argument("result", nargs="?", default="HEAD")
    ap.add_argument("--show", metavar="PATH", help="print the lost lines of this file")
    a = ap.parse_args()
    base = git("merge-base", a.fork, a.upstream).strip()
    if not base:
        raise SystemExit("sync_audit: no merge base of %s and %s" % (a.fork, a.upstream))
    names = lambda rev: set(git("diff", "--name-only", base, rev).split("\n")) - {""}
    both = sorted(f for f in names(a.fork) & names(a.upstream) if f.startswith(CODE) or f == "CMakeLists.txt")
    rows = []
    for f in both:
        added = fork_lines(base, a.fork, f)
        kept = set(l.strip() for l in git("show", "%s:%s" % (a.result, f)).split("\n"))
        lost = [l for l in added if l not in kept]
        if not lost:
            continue
        if a.show == f:
            print("\n".join(lost))
            return
        same = git("rev-parse", "%s:%s" % (a.result, f)).strip() == git("rev-parse", "%s:%s" % (a.upstream, f)).strip()
        rows.append((len(lost), len(added), same, f))
    if a.show:
        print("sync_audit: %s lost no fork line" % a.show)
        return
    print("merge base %s: %d code files changed on both sides, %d lost fork lines" % (base[:9], len(both), len(rows)))
    print("lost / added  upstream's file  path")
    for lost, added, same, f in sorted(rows, reverse=True):
        print("%4d / %-5d  %-15s  %s" % (lost, added, "yes" if same else "no", f))


if __name__ == "__main__":
    main()
