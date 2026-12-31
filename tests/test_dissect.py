#!/usr/bin/env python3
"""Self-test for tools/mg_dissect.py (both GGUF dissection and llama.cpp source autopsy)."""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DISSECT = REPO / "tools" / "mg_dissect.py"


def w_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def build_synthetic_muse_gguf(path: Path) -> None:
    buf = bytearray()
    kvs = [
        ("general.architecture", 8, "muse-glimmer"),
        ("general.alignment", 4, 32),
        ("muse-glimmer.block_count", 4, 52),
        ("muse-glimmer.embedding_length", 4, 6656),
        ("muse-glimmer.attention.head_count", 4, 32),
        ("muse-glimmer.attention.head_count_kv", 4, 2),
        ("muse-glimmer.attention.sliding_window", 4, 2048),
        ("muse-glimmer.final_logit_softcapping", 6, 20.0),
        ("muse-glimmer.logit_scale", 6, 0.19611613),
        ("tokenizer.ggml.model", 8, "gpt2"),
    ]
    tensors = [
        ("token_embd.weight", [64, 4], 42, bytes(4 * 18)),          # Q2_0 (4 blocks)
        ("blk.0.attn_q_norm.weight", [128], 0, np.full(128, 1.25, dtype=np.float32).tobytes()),
        ("blk.0.attn_k_norm.weight", [128], 0, np.ones(128, dtype=np.float32).tobytes()),
        ("blk.0.attn_gate.weight", [256, 1], 22, bytes(82)),        # IQ2_S
        ("blk.0.ffn_gate.weight", [256, 1], 17, bytes(74)),         # IQ2_XS
        ("blk.0.ffn_down.weight", [256, 1], 21, bytes(110)),        # IQ3_S
        ("output_norm.weight", [128], 0, np.ones(128, dtype=np.float32).tobytes()),
        ("output.weight", [64, 4], 42, bytes(4 * 18)),              # untied output
    ]

    buf.extend(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs)))
    for k, vt, val in kvs:
        w_str(buf, k)
        buf.extend(struct.pack("<I", vt))
        if vt == 8:
            w_str(buf, val)
        elif vt == 4:
            buf.extend(struct.pack("<I", val))
        elif vt == 6:
            buf.extend(struct.pack("<f", val))

    off = 0
    payload = bytearray()
    for name, dims, dt, raw in tensors:
        w_str(buf, name)
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", dt, off))
        payload.extend(raw)
        pad = (-len(payload)) % 32
        payload.extend(bytes(pad))
        off = len(payload)

    hdr_pad = (-len(buf)) % 32
    buf.extend(bytes(hdr_pad))
    buf.extend(payload)
    path.write_bytes(buf)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="mg_dissect_test_") as td:
        gguf_path = Path(td) / "synthetic_muse.gguf"
        json_path = Path(td) / "receipt.json"
        build_synthetic_muse_gguf(gguf_path)

        proc = subprocess.run(
            [sys.executable, str(DISSECT), str(gguf_path), "--llama-cpp-audit", "--json-out", str(json_path)],
            capture_output=True, text=True, check=True,
        )
        data = json.loads(json_path.read_text(encoding="utf-8"))

        g = data["gguf_dissection"]
        assert g["architecture"] == "muse-glimmer"
        assert g["n_tensors"] == 8
        assert g["attn_gate_layers"] == 1
        assert g["untied_output_weight"] is True
        assert set(g["dtype_census"].keys()) == {"Q2_0", "IQ2_S", "IQ2_XS", "IQ3_S", "F32"}
        assert abs(g["norm_audit"]["blk.0.attn_q_norm.weight"]["mean"] - 1.25) < 1e-6
        assert abs(g["norm_audit"]["blk.0.attn_k_norm.weight"]["mean"] - 1.0) < 1e-6

        a = data["llama_cpp_audit"]
        assert a["source_evidence"]["muse_glimmer"]["attn_gate_sigmoid"][0] > 0
        assert a["source_evidence"]["muse_glimmer"]["rope_pattern_nope"][0] > 0
        assert a["source_evidence"]["muse_glimmer"]["post_norm_eps"][0] > 0
        assert a["source_evidence"]["gemma4"]["v_eq_k_fallback"][0] > 0
        assert a["source_evidence"]["gemma4"]["proportional_rope"][0] > 0
        assert a["source_evidence"]["muse_spark"]["tokenizer_l4_202k"][0] > 0

        # Synthetic Vision Perception Encoder (mmproj) GGUF self-test (W0 + W1 temporal merge)
        mm_path = Path(td) / "synthetic_mmproj.gguf"
        mm_json = Path(td) / "mm_receipt.json"
        mbuf = bytearray()
        mkvs = [
            ("general.architecture", 8, "clip"),
            ("general.alignment", 4, 32),
            ("clip.projector_type", 8, "muse_glimmer_1_5"),
        ]
        w0 = np.ones((4, 3, 14, 14), dtype=np.float32) * 0.05
        w1 = w0.copy()
        w1[2] = -w0[2]  # filter #2 is a pure motion detector (cos = -1.0)
        mtensors = [
            ("v.patch_embd.weight", [14, 14, 3, 4], 0, w0.tobytes()),
            ("v.patch_embd.weight.1", [14, 14, 3, 4], 0, w1.tobytes()),
            ("v.blk.0.ln2.weight", [64], 0, np.ones(64, dtype=np.float32).tobytes()),
            ("mm.0.weight", [64, 4], 8, bytes(8 * 34)),
        ]
        mbuf.extend(struct.pack("<4sIQQ", b"GGUF", 3, len(mtensors), len(mkvs)))
        for k, vt, val in mkvs:
            w_str(mbuf, k)
            mbuf.extend(struct.pack("<I", vt))
            if vt == 8:
                w_str(mbuf, val)
            else:
                mbuf.extend(struct.pack("<I", val))
        moff = 0
        mpay = bytearray()
        for name, dims, dt, raw in mtensors:
            w_str(mbuf, name)
            mbuf.extend(struct.pack("<I", len(dims)))
            for d in dims:
                mbuf.extend(struct.pack("<Q", d))
            mbuf.extend(struct.pack("<IQ", dt, moff))
            mpay.extend(raw)
            mpay.extend(bytes((-len(mpay)) % 32))
            moff = len(mpay)
        mbuf.extend(bytes((-len(mbuf)) % 32))
        mbuf.extend(mpay)
        mm_path.write_bytes(mbuf)

        subprocess.run(
            [sys.executable, str(DISSECT), str(mm_path), "--json-out", str(mm_json)],
            capture_output=True, text=True, check=True,
        )
        mdata = json.loads(mm_json.read_text(encoding="utf-8"))["gguf_dissection"]
        va = mdata["vision_audit"]
        assert va["projector_type"] == "muse_glimmer_1_5"
        assert va["vision_layers"] == 1
        assert va["mm_projector_tensors"] == 1
        assert va["has_temporal_patch_merge"] is True
        assert va["W_diff"]["strongest_motion_filter"] == 2
        assert abs(va["W_diff"]["strongest_motion_cos_w0_w1"] - (-1.0)) < 1e-6

    print(
        f"PASS DISSECT_SELF_TEST: gguf_dtypes={sorted(g['dtype_census'].keys())} "
        f"vision_temporal_merge=VERIFIED llama_cpp_rev={a['llama_cpp_rev']}"
    )


if __name__ == "__main__":
    main()
