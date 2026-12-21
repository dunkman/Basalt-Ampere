"""HC8, Q8_0 and drafter preservation on a synthetic Qwen4 pack.

    python3 -m unittest discover -s tools/convert -p 'test_legacy_pack.py'"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hc8 as H  # noqa: E402
import legacy_pack as LP  # noqa: E402
from model_file import ModelFile, ModelWriter, Stream, append_sections, resplit, undo_append  # noqa: E402

# tiny geometry: 2 layers, hc 2 x embd 64 = dim 128, low_rank 32
LAYERS, HC_N, EMBD, LR = 2, 2, 64, 32
DIM = HC_N * EMBD


def bf16_bits(f32):
    u = f32.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def fp8_encode(w):
    """float32 matrix -> (E4M3FN codes, bf16 row scales), the hc_fp8 rounding (scale = RNE(amax/448))."""
    amax = np.abs(w).max(axis=1)
    scale = (amax / 448.0).astype(np.float32)
    scale_bf16 = bf16_bits(scale)
    scale_f = (scale_bf16.astype(np.uint32) << 16).view(np.float32)
    x = w / np.where(scale_f > 0, scale_f, 1.0)[:, None]
    # vectorized nearest via the decode table (ties to even code is not required here; tests use exact values)
    table = LP.E4M3.copy()
    table[np.isnan(table)] = np.inf
    flat = x.ravel()
    idx = np.argmin(np.abs(flat[:, None] - table[None, :]), axis=1).astype(np.uint8)
    codes = idx.reshape(w.shape)
    return codes, scale_bf16


def make_pack(dirpath: Path, scale_type="fp32"):
    rng = np.random.default_rng(7)
    path = dirpath / "mini.basalt"
    w = ModelWriter(str(path))

    def rnd(r, c):
        return rng.standard_normal((r, c), dtype=np.float32).astype(np.float32) * 0.05

    # hc_fp8: down/up for every layer + output + mtp input_mix, with exact-ish values
    fp8_tensors = {}
    blob = bytearray()

    def add_fp8(name, mat):
        codes, scales = fp8_encode(mat)
        r, c = mat.shape
        coff = len(blob)
        blob.extend(codes.tobytes())
        soff = len(blob)
        blob.extend(scales.astype("<u2").tobytes())
        fp8_tensors[name] = {"rows": r, "cols": c, "codes": coff, "scales": soff}
        return codes, scales

    hc_mats = {}
    for l in range(LAYERS):
        for p in ("attn", "ffn"):
            for wt, (r, c) in (("down", (LR, DIM)), ("up", (DIM, LR))):
                nm = f"blk.{l}.hc_{p}_{wt}.weight"
                hc_mats[nm] = rnd(r, c)
                add_fp8(nm, hc_mats[nm])
    for nm, (r, c) in (("output_hc_down.weight", (LR, DIM)), ("output_hc_up.weight", (DIM, LR))):
        hc_mats[nm] = rnd(r, c)
        add_fp8(nm, hc_mats[nm])
    for pre in ("attn_hyper_connection.", "mlp_hyper_connection.", "hyper_connection_mixer."):
        for wt, (r, c) in (("input_mix_weight_down", (LR, DIM)), ("input_mix_weight_up", (DIM, LR))):
            nm = "mtp." + pre + wt + ".weight"
            hc_mats[nm] = rnd(r, c)
            add_fp8(nm, hc_mats[nm])

    # dense pool: inject + norms bf16; mtp pool: block_inject bf16
    dense_blob = bytearray()
    dindex = []
    inj_mats = {}

    def dense_add(name, mat):
        off = len(dense_blob)
        raw = bf16_bits(mat).astype("<u2").tobytes()
        dense_blob.extend(raw)
        dindex.append(f"{name} 0 4 {off} {len(raw)} {off} {len(raw)} {mat.shape[1]} {mat.shape[0]} 0 0 1 0 0 0 0 0 0 0")

    for l in range(LAYERS):
        for p in ("attn", "ffn"):
            nm = f"blk.{l}.hc_{p}_inject.weight"
            inj_mats[nm] = rnd(HC_N, DIM)
            dense_add(nm, inj_mats[nm])
            dense_add(f"blk.{l}.hc_{p}_norm.weight", rnd(1, DIM))
    dense_add("token_embd.weight", rnd(8, EMBD))
    pool = len(dense_blob)
    dtext = f"# dense index v3\n# align 64 pool {pool} tensors {len(dindex)}\n" + "\n".join(dindex) + "\n"

    mtp_blob = bytearray()
    mindex = []

    def mtp_add(name, mat):
        off = len(mtp_blob)
        raw = bf16_bits(mat).astype("<u2").tobytes()
        mtp_blob.extend(raw)
        mindex.append(f"{name} bf16 {mat.shape[0]} {mat.shape[1]} {off} {len(raw)}")

    for pre in ("attn_hyper_connection.", "mlp_hyper_connection."):
        nm = pre + "block_inject_weight.weight"
        inj_mats["mtp." + nm] = rnd(HC_N, DIM)
        mtp_add(nm, inj_mats["mtp." + nm])
    mtp_add("fc_embedding.weight", rnd(LR, DIM))
    mtext = "\n".join(mindex) + "\n"

    # dense_i8: two projections with per-row int8 + fp32 scales
    di8_blob = bytearray()
    di8_tensors = {}
    di8_mats = {}
    for nm, (o, i) in (("blk.0.attn_gate.weight", (128, EMBD)), ("blk.1.ssm_out.weight", (EMBD, 128))):
        wmat = rnd(o, i)
        scale = (np.abs(wmat).max(axis=1) / 127.0).astype(np.float32)
        codes = np.clip(np.rint(wmat / np.where(scale > 0, scale, 1)[:, None]), -127, 127).astype(np.int8)
        coff = len(di8_blob)
        di8_blob.extend(codes.tobytes())
        soff = len(di8_blob)
        di8_blob.extend(np.zeros((-soff) % 256, np.uint8).tobytes())
        soff = len(di8_blob)
        scale = scale.astype("<f2" if scale_type == "fp16" else "<f4")
        di8_blob.extend(scale.tobytes())
        di8_blob.extend(np.zeros((-len(di8_blob)) % 256, np.uint8).tobytes())
        di8_tensors[nm] = {"offset": coff, "in": i, "out": o, "scales_offset": soff, "scales_zero": 0}
        di8_mats[nm] = (codes, scale)

    # head_i8
    head_w = rnd(16, EMBD)
    hscale = (np.abs(head_w).max(axis=1) / 127.0).astype(np.float32)
    hcodes = np.clip(np.rint(head_w / np.where(hscale > 0, hscale, 1)[:, None]), -127, 127).astype(np.int8)
    hblob = bytearray(hcodes.tobytes())
    hblob.extend(np.zeros((-len(hblob)) % 256, np.uint8).tobytes())
    hsoff = len(hblob)
    hblob.extend(hscale.astype("<f4").tobytes())

    # dflash2 tensors-format with 2 targets
    targets = [0, 1]
    df_blob = bytearray()
    df_tensors = {}

    def df_add(name, arr_bf16, dtype, shape):
        off = len(df_blob)
        raw = arr_bf16.tobytes()
        df_blob.extend(raw)
        df_tensors[name] = {"shape": shape, "offset": off, "bytes": len(raw), "type": dtype}

    fc = rnd(EMBD, EMBD * len(targets))
    df_add("fc.weight", bf16_bits(fc), "BF16", list(fc.shape))
    df_add("hidden_norm.weight", bf16_bits(rnd(1, EMBD)).ravel(), "BF16", [EMBD])
    df_add("norm.weight", bf16_bits(rnd(1, EMBD)).ravel(), "BF16", [EMBD])
    for l in range(2):
        for suf, (r, c) in (("self_attn.q_proj.weight", (256, EMBD)), ("self_attn.k_proj.weight", (32, EMBD)),
                            ("self_attn.v_proj.weight", (32, EMBD)), ("self_attn.o_proj.weight", (EMBD, 256)),
                            ("mlp.gate_proj.weight", (128, EMBD)), ("mlp.up_proj.weight", (128, EMBD)),
                            ("mlp.down_proj.weight", (EMBD, 128))):
            df_add(f"layers.{l}.{suf}", bf16_bits(rnd(r, c)), "BF16", [r, c])
        df_add(f"layers.{l}.input_layernorm.weight", bf16_bits(rnd(1, EMBD)).ravel(), "BF16", [EMBD])
        df_add(f"layers.{l}.post_attention_layernorm.weight", bf16_bits(rnd(1, EMBD)).ravel(), "BF16", [EMBD])
        df_add(f"layers.{l}.self_attn.q_norm.weight", bf16_bits(rnd(1, 128)).ravel(), "BF16", [128])
        df_add(f"layers.{l}.self_attn.k_norm.weight", bf16_bits(rnd(1, 128)).ravel(), "BF16", [128])

    meta = {
        "format": "basalt", "version": 2, "name": "mini",
        "gguf_kv": {
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": LAYERS,
            "qwen4exp.hyper_connection.count": HC_N,
            "qwen4exp.embedding_length": EMBD,
            "qwen4exp.hyper_connection.low_rank": LR,
        },
        "tensors": {},
        "hc_fp8": {"section": "hc_fp8", "bytes": len(blob), "align": 256, "scale": "bf16",
                    "codes": "E4M3FN [rows][cols] row-major", "scales": "BF16 [rows]", "tensors": fp8_tensors},
        "dense_i8": {"section": "dense_i8", "bytes": len(di8_blob), "scale": scale_type, "tensors": di8_tensors},
        "head_i8": {"section": "head_i8", "bytes": len(hblob), "in": EMBD, "out": 16, "align": 256,
                    "scales_offset": hsoff, "scale": "fp32"},
        "dflash2": {"section": "dflash2", "format": "tensors", "layers": 2, "block": 8,
                    "mask_token_id": 248077, "target_layers": targets, "window": 2048, "causal": True,
                    "heads": 16, "kv_heads": 2, "head_dim": 128, "ff": 128, "rope_theta": 10000000.0,
                    "eps": 1e-6, "conv_group": 16, "rank": 256, "top_k": 16, "tensors": df_tensors},
    }

    w.add_bytes("dense", bytes(dense_blob))
    w.add_bytes("dense.index", dtext.encode())
    # pad dense.index's section gap is internal (2MiB align); entries must stay ordered
    w.add_bytes("mtp/dense", bytes(mtp_blob))
    w.add_bytes("mtp/dense.index", mtext.encode())
    w.add_bytes("dense_i8", bytes(di8_blob))
    w.add_bytes("head_i8", bytes(hblob))
    w.add_bytes("hc_fp8", bytes(blob))
    w.add_bytes("dflash2", bytes(df_blob))
    w.add_bytes("meta", json.dumps(meta).encode())
    w.close()
    return path, {"hc": hc_mats, "inj": inj_mats, "di8": di8_mats, "head": (hcodes, hscale)}


class TestLegacyPack(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.pack, self.mats = make_pack(self.dir)
        self.undo = self.dir / "undo"

    def tearDown(self):
        self.tmp.cleanup()

    def die(self, msg):
        raise AssertionError(msg)

    def adapt(self):
        class A:
            pass
        a = A()
        a.into = str(self.pack)
        a.undo_dir = str(self.undo)
        LP.add_legacy_pack(a, self.die)

    def test_parts_are_refused_before_any_write(self):
        out = self.dir / "parts"
        out.mkdir()
        files = [Path(p) for p in resplit(str(self.pack), str(out), 12 << 20)]
        self.assertGreater(len(files), 1)
        self.pack = files[0]
        before = [p.read_bytes() for p in files]
        with self.assertRaisesRegex(ValueError, "join it first"):
            self.adapt()
        self.assertFalse(self.undo.exists())
        self.assertEqual([p.read_bytes() for p in files], before)

    def test_full_adaptation(self):
        original = ModelFile(str(self.pack))
        df = json.loads(original.read("meta"))["dflash2"]
        drafter = original.read("dflash2")
        self.adapt()
        m = ModelFile(str(self.pack))
        meta = json.loads(m.read("meta"))
        for sec in ("hc8", "gguf_extra", "dflash2", "dense.index", "mtp/dense.index"):
            self.assertTrue(m.verify(sec), sec)
        # hc8 covers every required matrix
        table = H.read_table(m.read("hc8"))
        for l in range(LAYERS):
            for p in ("attn", "ffn"):
                for wt in ("down", "up", "inject"):
                    self.assertIn(f"blk.{l}.hc_{p}_{wt}.weight", table)
        self.assertIn("output_hc_down.weight", table)
        self.assertIn("mtp.hyper_connection_mixer.input_mix_weight_down.weight", table)
        self.assertIn("mtp.attn_hyper_connection.block_inject_weight.weight", table)
        # gguf_extra tensors registered with section pointer + Q8_0 type
        for nm in self.mats["di8"]:
            t = meta["tensors"][nm]
            self.assertEqual(t["type_id"], 8)
            self.assertEqual(t["section"], "gguf_extra")
        self.assertEqual(meta["tensors"]["output.weight"]["section"], "gguf_extra")
        self.assertEqual(meta["dflash2"], df)
        self.assertEqual(m.read("dflash2"), drafter)
        self.assertNotIn("dflash2/data", m.names())
        self.assertNotIn("hc_fp8", meta)
        # index rows added
        di = m.read("dense.index").decode()
        self.assertIn("blk.0.hc_attn_down.weight", di)
        mi = m.read("mtp/dense.index").decode()
        self.assertIn("attn_hyper_connection.input_mix_weight_down.weight", mi)

    def test_hc8_values_match_fp8_source(self):
        self.adapt()
        m = ModelFile(str(self.pack))
        table = H.read_table(m.read("hc8"))
        # blk.0.hc_attn_down comes from hc_fp8: dequantize both sides and compare scales/codes structure
        rows, cols, srow, blob = table["blk.0.hc_attn_down.weight"]
        self.assertEqual((rows, cols), (LR, DIM))
        self.assertEqual(len(blob), rows * cols + rows * srow * 2)
        # inject comes from bf16 dense: must equal hc8.quantize of the source matrix bit for bit
        inj = self.mats["inj"]["blk.0.hc_attn_inject.weight"]
        self.assertEqual(table["blk.0.hc_attn_inject.weight"][3], H.quantize(bf16_bits(inj)))

    def test_repack_without_fp8_or_hc8(self):
        original = ModelFile(str(self.pack))
        fp8 = json.loads(original.read("meta"))["hc_fp8"]["tensors"]
        raw = original.read("hc_fp8")
        self.adapt()
        m = ModelFile(str(self.pack))
        pools = {key: m.read(key) for key in ("dense", "mtp/dense")}
        indices = m.read("dense.index"), m.read("mtp/dense.index")
        copied = H.section(lambda sec, off, n: pools[sec][off:off + n], *indices)
        self.assertEqual(copied, m.read("hc8"))
        seen = set()
        for name, section, off, size, _, r, c in H._matrices(*indices):
            if name not in fp8:
                continue
            t = fp8[name]
            codes = np.frombuffer(raw, np.uint8, r * c, t["codes"]).reshape(r, c)
            sc = np.frombuffer(raw, "<u2", r, t["scales"])
            expected = bf16_bits(LP.E4M3[codes] * (sc.astype(np.uint32) << 16).view(np.float32)[:, None])
            self.assertEqual(pools[section][off:off + size], expected.tobytes(), name)
            seen.add(name)
        self.assertEqual(seen, set(fp8))

    def test_old_adapter_output_is_refused_before_writing(self):
        for what in ("DFlash 2", "MTP"):
            with self.subTest(what=what):
                w = ModelWriter(str(self.pack))
                meta = {"gguf_kv": {"general.architecture": "qwen4exp"}}
                if what == "DFlash 2":
                    meta["dflash2"] = {"section": "dflash2/data", "target_layer_ids": [1]}
                else:
                    w.add_bytes("mtp/dense.index", b"fc_embedding.weight q8_0 32 32 0 1088\n"
                                b"mlp_hyper_connection.input_mix_weight_down.weight bf16 1 32 0 64\n")
                w.add_bytes("meta", json.dumps(meta).encode())
                w.close()
                before = self.pack.read_bytes()
                with self.assertRaisesRegex(AssertionError, what):
                    self.adapt()
                self.assertFalse(self.undo.exists())
                self.assertEqual(self.pack.read_bytes(), before)

    def test_rollback_refuses_a_later_edit_and_a_corrupt_backup(self):
        self.adapt()
        adapted = self.pack.read_bytes()
        later = self.dir / "later"
        append_sections(str(self.pack), {"extra": b"x"}, b"{}", str(later))
        with self.assertRaisesRegex(ValueError, "does not match"):
            undo_append(str(self.pack), str(self.undo))
        self.assertEqual(ModelFile(str(self.pack)).read("extra"), b"x")
        undo_append(str(self.pack), str(later))
        backup = self.undo / (b"mtp/dense".hex() + ".bin")
        backup.write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "does not match"):
            undo_append(str(self.pack), str(self.undo))
        self.assertEqual(self.pack.read_bytes(), adapted)

    def test_projection_rows_match_one_shot_quantization(self):
        for scale_type in ("fp16", "fp32"):
            with self.subTest(scale=scale_type):
                self.pack, self.mats = make_pack(self.dir, scale_type)
                self.undo = self.dir / scale_type
                self.adapt()
                m = ModelFile(str(self.pack))
                tensors = json.loads(m.read("meta"))["tensors"]
                blob = m.read("gguf_extra")
                for name, (codes, scale) in {**self.mats["di8"], "output.weight": self.mats["head"]}.items():
                    rec = tensors[name]
                    expected = LP.S.q8_0(codes.astype(np.float32) * scale.astype(np.float32)[:, None])
                    self.assertEqual(blob[rec["offset"]:rec["offset"] + rec["bytes"]], expected, name)

    def test_short_stream_keeps_original_pack(self):
        before = self.pack.read_bytes()
        changes = {"dense.index": b"changed", "gguf_extra": Stream(100, [b"short"])}
        with self.assertRaisesRegex(ValueError, "unexpected size"):
            append_sections(str(self.pack), changes, b"{}", str(self.undo), replace=("dense.index",))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_both_tables_select_hc8_only_after_adaptation(self):
        self.adapt()
        table = ModelFile(str(self.pack)).read("hc8")
        undo_append(str(self.pack), str(self.undo))
        original = ModelFile(str(self.pack))
        append_sections(str(self.pack), {"hc8": table}, original.read("meta"), str(self.dir / "both"))
        before = self.pack.read_bytes()
        self.undo = self.dir / "both-undo"
        self.adapt()
        m = ModelFile(str(self.pack))
        self.assertNotIn("hc_fp8", json.loads(m.read("meta")))
        self.assertEqual(m.read("hc8"), table)
        self.assertEqual(m.sections["hc_fp8"], original.sections["hc_fp8"])
        undo_append(str(self.pack), str(self.undo))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_idempotent_second_run_and_rollback(self):
        original = self.pack.read_bytes()
        self.adapt()
        adapted = self.pack.read_bytes()
        self.adapt()
        self.assertEqual(self.pack.read_bytes(), adapted)
        undo_append(str(self.pack), str(self.undo))
        self.assertEqual(self.pack.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
