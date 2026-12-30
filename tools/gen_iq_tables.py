#!/usr/bin/env python3
"""Extract exact GGML IQ lookup tables from llama.cpp/ggml/src/ggml-common.h.

Emits x86-64 Intel-syntax .rodata assembly tables and JSON metadata under build/:
  - kmask_iq2xs[8]     (uint8_t  -> .byte)
  - ksigns_iq2xs[128]  (uint8_t  -> .byte)
  - iq2xs_grid[512]    (uint64_t -> .quad)
  - iq2s_grid[1024]    (uint64_t -> .quad)
  - iq3s_grid[512]     (uint32_t -> .long)
"""

import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def strip_c_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//.*", "", text)


def parse_int_expr(tok: str) -> int:
    s = tok.strip()
    s = re.sub(r"\bU?INT(?:8|16|32|64)_C\s*\(([^)]+)\)", r"\1", s)
    m = re.fullmatch(r"(.+?)\s*<<\s*(.+)", s)
    if m:
        return parse_int_expr(m.group(1)) << parse_int_expr(m.group(2))
    s = re.sub(r"[uUlL]+$", "", s.strip("() "))
    return int(s, 0)


def resolve_ggml_src() -> Path:
    env = os.environ.get("LLAMA_CPP_DIR")
    candidates = []
    if env:
        candidates.append(Path(env) / "ggml" / "src")
    candidates.append(REPO.parent / "llama.cpp" / "ggml" / "src")
    candidates.append(Path.home() / "Projects" / "llama.cpp" / "ggml" / "src")
    for p in candidates:
        if p.is_dir():
            return p
    raise SystemExit("ERROR: missing llama.cpp ggml/src directory (set LLAMA_CPP_DIR)")


def find_table(src_root: Path, sym: str, expected_len: int):
    # 1. Modern ggml-common.h macro format:
    #    GGML_TABLE_BEGIN(type, sym, size) ... GGML_TABLE_END()
    macro_pat = re.compile(
        rf"GGML_TABLE_BEGIN\s*\([^,]+,\s*{re.escape(sym)}\s*,\s*[^)]+\)(.*?)GGML_TABLE_END\s*\(\s*\)",
        flags=re.S,
    )
    # 2. Classic C array initializer fallback:
    arr_pat = re.compile(
        rf"\b{re.escape(sym)}\s*\[[^\]]*\]\s*=\s*\{{([^;]+)\}}",
        flags=re.S,
    )

    # Check ggml-common.h first for speed and determinism
    files = []
    common_h = src_root / "ggml-common.h"
    if common_h.is_file():
        files.append(common_h)
    for ext in ("*.h", "*.c", "*.inc"):
        for p in sorted(src_root.rglob(ext)):
            if p != common_h:
                files.append(p)

    for p in files:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if sym not in txt:
            continue
        clean = strip_c_comments(txt)
        for pat in (macro_pat, arr_pat):
            m = pat.search(clean)
            if not m:
                continue
            raw_items = [x.strip() for x in m.group(1).split(",") if x.strip()]
            try:
                vals = [parse_int_expr(x) for x in raw_items]
            except ValueError:
                continue
            if len(vals) == expected_len:
                return p.name, vals

    raise SystemExit(f"ERROR: could not extract {sym}[{expected_len}] under {src_root}")


def format_asm_table(sym: str, vals: list[int], width: str) -> list[str]:
    align = 16 if width in (".quad", ".long") else 8
    lines = [f".align {align}", f".globl {sym}", f"{sym}:"]
    if width == ".quad":
        for i in range(0, len(vals), 4):
            row = ", ".join(f"0x{v & 0xffffffffffffffff:016x}" for v in vals[i:i + 4])
            lines.append(f"    .quad {row}")
    elif width == ".long":
        for i in range(0, len(vals), 8):
            row = ", ".join(f"0x{v & 0xffffffff:08x}" for v in vals[i:i + 8])
            lines.append(f"    .long {row}")
    else:
        for i in range(0, len(vals), 16):
            row = ", ".join(f"0x{v & 0xff:02x}" for v in vals[i:i + 16])
            lines.append(f"    .byte {row}")
    return lines


def main() -> None:
    src_root = resolve_ggml_src()
    specs = [
        ("kmask_iq2xs", 8, ".byte"),
        ("ksigns_iq2xs", 128, ".byte"),
        ("iq2xs_grid", 512, ".quad"),
        ("iq2s_grid", 1024, ".quad"),
        ("iq3s_grid", 512, ".long"),
        ("iq3xxs_grid", 256, ".long"),
        ("iq2xxs_grid", 256, ".quad"),
        ("iq1s_grid", 2048, ".quad"),
        ("kvalues_iq4nl", 16, ".byte"),
    ]

    out_dir = REPO / "build"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {}
    combined_lines = [".intel_syntax noprefix", ".section .rodata"]

    for sym, expected_len, width in specs:
        src_name, vals = find_table(src_root, sym, expected_len)
        meta[sym] = {"src": src_name, "len": expected_len, "width": width, "values": vals}
        tbl_lines = format_asm_table(sym, vals, width)
        combined_lines.extend(tbl_lines)

        single_asm = (
            [".intel_syntax noprefix", ".section .rodata"]
            + tbl_lines
            + ['.section .note.GNU-stack,"",@progbits', ""]
        )
        (out_dir / f"mg_{sym}.s").write_text("\n".join(single_asm), encoding="utf-8")
        print(f"EXTRACTED {sym}[{expected_len}] ({width}) <- {src_name}")

    combined_lines.extend(['.section .note.GNU-stack,"",@progbits', ""])
    (out_dir / "mg_iq_tables.s").write_text("\n".join(combined_lines), encoding="utf-8")
    (out_dir / "mg_iq_tables.json").write_text(json.dumps(meta), encoding="utf-8")

    # Backward-compatible IQ2_S-specific artifacts
    iq2s_asm = (
        [".intel_syntax noprefix", ".section .rodata"]
        + format_asm_table("iq2s_grid", meta["iq2s_grid"]["values"], ".quad")
        + format_asm_table("kmask_iq2xs", meta["kmask_iq2xs"]["values"], ".byte")
        + ['.section .note.GNU-stack,"",@progbits', ""]
    )
    (out_dir / "mg_iq2s_tables.s").write_text("\n".join(iq2s_asm), encoding="utf-8")
    (out_dir / "mg_iq2s_tables.json").write_text(
        json.dumps(
            {
                "grid_src": meta["iq2s_grid"]["src"],
                "mask_src": meta["kmask_iq2xs"]["src"],
                "iq2s_grid": meta["iq2s_grid"]["values"],
                "kmask_iq2xs": meta["kmask_iq2xs"]["values"],
            }
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
