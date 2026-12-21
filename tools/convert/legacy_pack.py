"""Adapt a Qwen4 pack for HC8 without a source checkpoint.

    python3 tools/convert/convert.py --legacy-pack --into PACK.basalt --undo-dir DIR

Restore missing dense and MTP hyper-connection matrices from E4M3FN codes and BF16 row scales.
Build HC8 from the same BF16 rows used when repacking, and preserve the upstream DFlash 2 layout.
The original FP8 section stays on disk; --roll-back restores the original metadata and dense sections.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

import numpy as np

import hc8 as H
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from convert_job import check_drafter_source  # noqa: E402
from model_file import ModelFile, Stream, append_sections  # noqa: E402

E4M3 = S.fp8_e4m3_table()
TYPE_Q8_0 = 8


def _restore_dense(m: ModelFile, meta: dict, updates: dict, die) -> tuple[bytes, bytes | None]:
    """Restore missing BF16 rows, including the MTP matrices --sections-from copies."""
    kv = meta["gguf_kv"]
    layers = int(kv.get("qwen4exp.block_count", 0))
    dim = int(kv.get("qwen4exp.hyper_connection.count", 0)) * int(kv.get("qwen4exp.embedding_length", 0))
    lr = int(kv.get("qwen4exp.hyper_connection.low_rank", 0))
    if min(layers, dim, lr) <= 0:
        die("legacy-pack: invalid qwen4exp hyper-connection geometry")
    if "hc_fp8" not in m.sections or not meta.get("hc_fp8"):
        die("legacy-pack: no hc_fp8 section to take the down/up matrices from")
    fp8 = (meta.get("hc_fp8") or {}).get("tensors") or {}
    raw = m.read("hc_fp8")

    def append_matrix(section, tail, align, name, r, c):
        t = fp8.get(name) or fp8.get(name.removeprefix("mtp."))
        if not t or (t["rows"], t["cols"]) != (r, c):
            die(f"legacy-pack: hc_fp8 lacks a {r} x {c} matrix for {name}")
        codes = np.frombuffer(raw, np.uint8, count=r * c, offset=int(t["codes"])).reshape(r, c)
        sc = np.frombuffer(raw, "<u2", count=r, offset=int(t["scales"]))
        scale = (sc.astype(np.uint32) << 16).view(np.float32)
        data = S.bf16_bytes(E4M3[codes] * scale[:, None], "F32")
        start = m.section(section)[1]
        tail.extend(b"\0" * (-(start + len(tail)) % align))
        off = start + len(tail)
        tail.extend(data)
        return off, len(data)

    shapes = (("down", lr, dim), ("up", dim, lr))
    dense_index = m.read("dense.index")
    text = dense_index.decode()
    header = re.search(r"# align (\d+) pool (\d+) tensors (\d+)", text)
    if not header or not int(header[1]):
        die("legacy-pack: dense.index has no valid align/pool header")
    align, pool = int(header[1]), int(header[2])
    rows = H._dense_rows(text)
    names = [f"blk.{i}.hc_{p}_" for i in range(layers) for p in ("attn", "ffn")]
    for pre in names:
        if pre + "inject.weight" not in rows:
            die(f"legacy-pack: dense.index lacks {pre}inject.weight")
    tail = bytearray()
    extra = []
    for pre in [*names, "output_hc_"]:
        for suffix, r, c in shapes:
            key = pre + suffix + ".weight"
            if key in rows:
                continue
            off, size = append_matrix("dense", tail, align, key, r, c)
            pool += -pool % align
            extra.append(f"{key} 0 4 {off} {size} {pool} {size} {c} {r} 0 0 1 0 0 0 0 0 0 0")
            pool += size
    if extra:
        text = text[:header.start()] + f"# align {align} pool {pool} tensors {len(rows) + len(extra)}" + text[header.end():]
        updates["dense.index"] = dense_index = (text.rstrip() + "\n" + "\n".join(extra) + "\n").encode()
        updates["dense"] = m.read("dense") + tail

    mtp_index = None
    if "mtp/dense.index" in m.sections:
        mtp_index = m.read("mtp/dense.index")
        rows = H._dense_rows(mtp_index.decode())
        tail = bytearray()
        extra = []
        for pre in ("attn_hyper_connection", "mlp_hyper_connection", "hyper_connection_mixer"):
            for suffix, r, c in shapes:
                key = f"{pre}.input_mix_weight_{suffix}.weight"
                if key in rows:
                    continue
                off, size = append_matrix("mtp/dense", tail, 256, "mtp." + key, r, c)
                extra.append(f"{key} bf16 {r} {c} {off} {size}")
        if extra:
            updates["mtp/dense"] = m.read("mtp/dense") + tail
            updates["mtp/dense.index"] = mtp_index = mtp_index.rstrip() + b"\n" + ("\n".join(extra) + "\n").encode()
            dense_info = (meta.get("mtp") or {}).get("dense")
            if isinstance(dense_info, dict) and "sha256" in dense_info:
                dense_info["sha256"] = hashlib.sha256(updates["mtp/dense"]).hexdigest()

    return dense_index, mtp_index


def _restore_hc(m: ModelFile, meta: dict, updates: dict, die) -> None:
    dense_index, mtp_index = _restore_dense(m, meta, updates, die)
    with open(m.path, "rb") as f:
        def read(section, offset, size):
            start, length = m.section(section)
            if section in updates:
                length = len(updates[section])
            if offset < 0 or size < 0 or offset + size > length:
                die(f"legacy-pack: index runs past {section}")
            if section in updates:
                return updates[section][offset:offset + size]
            f.seek(start + offset)
            return f.read(size)

        updates["hc8"] = H.section(read, dense_index, mtp_index)
    # The loader selects FP8 by this record, even on a pack with a complete HC8 table.
    del meta["hc_fp8"]


def _gguf_extra_section(m: ModelFile, meta: dict, die):
    """Stream row-scaled int8 projections into GGUF Q8_0 without expanding the entire head in memory."""
    additions, plan = {}, []
    total = 0
    dense = meta.get("dense_i8") or {}
    sections = [(name, "dense_i8", rec, dense.get("scale", "fp32"))
                for name, rec in (dense.get("tensors") or {}).items()]
    if meta.get("head_i8"):
        sections.append(("output.weight", "head_i8", meta["head_i8"], "fp32"))
    for name, section, rec, scale in sections:
        start, length = m.section(section)
        cols, rows = int(rec["in"]), int(rec["out"])
        codes, scales = int(rec.get("offset", 0)), int(rec["scales_offset"])
        dtype = {"fp16": "<f2", "fp32": "<f4"}.get(scale)
        if (not dtype or cols % 32 or min(rows, cols) <= 0 or min(codes, scales) < 0 or
                codes + rows * cols > length or scales + rows * np.dtype(dtype).itemsize > length):
            die(f"legacy-pack: invalid {section} layout for {name}")
        size = rows * (cols // 32) * 34
        additions[name] = {"type": "Q8_0", "type_id": TYPE_Q8_0, "shape": [cols, rows],
                           "bytes": size, "offset": total, "section": "gguf_extra"}
        pad = -size % 256
        plan.append((start + codes, start + scales, rows, cols, dtype, pad))
        total += size + pad

    def chunks():
        with open(m.path, "rb") as src:
            for codes, scales, rows, cols, dtype, pad in plan:
                src.seek(scales)
                scale = np.fromfile(src, dtype, count=rows).astype(np.float32)
                src.seek(codes)
                step = max(1, (1 << 22) // cols)
                for i in range(0, rows, step):
                    count = min(rows - i, step)
                    block = np.fromfile(src, np.int8, count=count * cols).reshape(count, cols)
                    yield S.q8_0(block.astype(np.float32) * scale[i:i + count, None])
                if pad:
                    yield b"\0" * pad

    return (Stream(total, chunks()) if plan else None), additions


def add_legacy_pack(a, die) -> None:
    """Backfill the Qwen4 HC8 and Q8_0 copies without changing any drafter metadata or bytes for DFlash 2."""
    pack = pathlib.Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    m = ModelFile(str(pack), one_file=True)
    meta = json.loads(m.read("meta"))
    arch = (meta.get("gguf_kv") or {}).get("general.architecture")
    if arch != "qwen4exp":
        die(f"{pack}: --legacy-pack supports qwen4exp packs (got {arch!r})")
    check_drafter_source(m, meta, die)
    updates = {}
    if "hc8" not in m.sections or meta.get("hc_fp8"):
        _restore_hc(m, meta, updates, die)
    if "gguf_extra" not in m.sections:
        blob, additions = _gguf_extra_section(m, meta, die)
        if blob:
            meta.setdefault("tensors", {}).update(additions)
            updates["gguf_extra"] = blob
    if updates:
        replaced = tuple(k for k in updates if k in m.sections)
        encoded = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        append_sections(str(pack), updates, encoded, a.undo_dir, replace=replaced)
        print(f"legacy-pack: updated {', '.join(updates)}")
        m = ModelFile(str(pack))
    if not all(m.verify(n) for n in m.names()):
        die(f"{pack}: section verification failed after adaptation")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections, all sha256 ok")
