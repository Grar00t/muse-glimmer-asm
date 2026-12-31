#!/usr/bin/env python3
import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.models.muse_glimmer import (
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerVisionModel,
)


def make_asymmetric_image(path: Path, width: int = 896, height: int = 672) -> Path:
    yy, xx = np.mgrid[0:height, 0:width]
    r = (255.0 * xx / max(width - 1, 1)).astype(np.uint8)
    g = (255.0 * yy / max(height - 1, 1)).astype(np.uint8)
    b = (((xx // 28) + (yy // 28) * 2) % 4 * 85).astype(np.uint8)
    img = Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, 160, 120], fill=(255, 0, 0))
    draw.ellipse([width - 170, 20, width - 20, 170], fill=(0, 255, 0))
    draw.polygon([(20, height - 20), (180, height - 20), (40, height - 180)], fill=(0, 0, 255))
    draw.rectangle([width - 140, height - 100, width - 20, height - 20], fill=(255, 255, 0))
    for x in range(0, width, 112):
        draw.line([(x, 0), (x, height)], fill=(255, 255, 255), width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def load_index(model_dir: Path) -> dict[str, str]:
    with open(model_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
        return json.load(f)["weight_map"]


def load_vision_tensors(model_dir: Path, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    wmap = load_index(model_dir)
    vision_keys = sorted(
        k for k in wmap
        if any(p in k for p in ("vision_tower", "vision_adapter", "vision_projection", "perception_emb_norm"))
    )
    by_shard: dict[str, list[str]] = {}
    for k in vision_keys:
        by_shard.setdefault(wmap[k], []).append(k)
    print(f"[INFO] vision_keys={len(vision_keys)} shards={sorted(by_shard)}")
    tensors: dict[str, torch.Tensor] = {}
    for shard, keys in sorted(by_shard.items()):
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as f:
            for k in keys:
                tensors[k] = f.get_tensor(k).to(dtype=dtype)
    return tensors


def resolve_vision_holder(meta_model):
    candidates = [meta_model]
    inner = getattr(meta_model, "model", None)
    if inner is not None:
        candidates.insert(0, inner)
    for obj in candidates:
        if all(hasattr(obj, a) for a in ("vision_tower", "vision_adapter", "vision_projection")):
            return obj
    raise RuntimeError("تعذّر إيجاد (vision_tower, vision_adapter, vision_projection).")


def strip_and_load(mod: torch.nn.Module, raw: dict[str, torch.Tensor], prefixes: tuple[str, ...], name: str):
    expected = set(mod.state_dict().keys())
    if not expected:
        print(f"[INFO] {name}: no learnable state ({type(mod).__name__})")
        return
    matched = {}
    for k, v in raw.items():
        for p in prefixes:
            if k.startswith(p) and k[len(p):] in expected:
                matched[k[len(p):]] = v
                break
    missing = sorted(expected - set(matched))
    if missing:
        raise RuntimeError(f"[{name}] مفاتيح ناقصة ({len(missing)}): {missing[:10]}")
    info = mod.load_state_dict(matched, strict=True, assign=True)
    print(f"[OK] loaded {name}: tensors={len(matched)} missing={len(info.missing_keys)} unexpected={len(info.unexpected_keys)}")


def unwrap_tensor(out) -> torch.Tensor:
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        emb = out.pooler_output
    else:
        emb = out
    while isinstance(emb, (list, tuple)):
        tensors = [x for x in emb if torch.is_tensor(x)]
        if tensors:
            emb = torch.cat([t.reshape(-1, t.shape[-1]) for t in tensors], dim=0)
            break
        if len(emb) == 0:
            raise RuntimeError("مخرج فارغ من get_image_features")
        emb = emb[0]
    if not torch.is_tensor(emb):
        raise RuntimeError(f"تعذّر استخراج Tensor من المخرج: {type(emb)}")
    if emb.ndim == 3 and emb.shape[0] == 1:
        emb = emb[0]
    return emb


def save_tensor_stats(t: torch.Tensor, path: Path, label: str) -> np.ndarray:
    arr = t.detach().float().cpu().contiguous().numpy()
    print(
        f"[OK] {label}: shape={arr.shape} finite={np.isfinite(arr).all()} "
        f"mean={arr.mean():.6e} std={arr.std():.6e} l2_mean={np.linalg.norm(arr, axis=-1).mean():.6f}"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npy":
        np.save(path, arr)
    else:
        arr.tofile(path)
    print(f"[OK] saved {label}: {path} ({path.stat().st_size} bytes)")
    return arr


def stats(a: np.ndarray, b: np.ndarray):
    d = b - a
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    tok_cos = np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-30)
    tok_rmse = np.sqrt(np.mean(d * d, axis=-1))
    return dict(
        max_abs=float(np.max(np.abs(d))),
        mae=float(np.mean(np.abs(d))),
        rmse=float(np.sqrt(np.mean(d * d))),
        rel_frob=float(np.linalg.norm(d) / (na + 1e-30)),
        global_cos=float(np.dot(a.ravel(), b.ravel()) / (na * nb + 1e-30)),
        norm_ratio=float(nb / (na + 1e-30)),
        tok_cos=tok_cos,
        tok_rmse=tok_rmse,
    )


def compare_arrays(a: np.ndarray, b: np.ndarray, name_a: str, name_b: str, grid_hw: str | None):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    print(f"\n=== COMPARE {name_a} vs {name_b} ===")
    print(f"shapes: {name_a}={a.shape} {name_b}={b.shape}")
    if a.shape != b.shape:
        raise ValueError(f"تباين في الشكل: {a.shape} != {b.shape}")
    s = stats(a, b)
    tc, tr = s["tok_cos"], s["tok_rmse"]
    print(f"global:   cos={s['global_cos']:.8f}  rmse={s['rmse']:.6e}  mae={s['mae']:.6e}  max_abs={s['max_abs']:.6e}  rel_frob={s['rel_frob']:.6e}")
    print(f"norms:    ||{name_a}||={np.linalg.norm(a):.6f}  ||{name_b}||={np.linalg.norm(b):.6f}  ratio={s['norm_ratio']:.6f}")
    print(f"tok_cos:  min={tc.min():.6f} (idx={int(np.argmin(tc))})  p05={np.percentile(tc, 5):.6f}  median={np.median(tc):.6f}  mean={tc.mean():.6f}  max={tc.max():.6f}")
    print(f"tok_rmse: min={tr.min():.6e}  median={np.median(tr):.6e}  mean={tr.mean():.6e}  max={tr.max():.6e} (idx={int(np.argmax(tr))})")
    if grid_hw:
        gh, gw = (int(x) for x in grid_hw.split(","))
        if gh * gw == a.shape[0]:
            b_t = b.reshape(gw, gh, a.shape[1]).transpose(1, 0, 2).reshape(a.shape)
            st = stats(a, b_t)
            print(f"[GRID_TRANSPOSE {gw}x{gh}->{gh}x{gw}] cos={st['global_cos']:.8f} rmse={st['rmse']:.6e} rel_frob={st['rel_frob']:.6e}")


def load_array(path: Path, expected_dim: int | None = None) -> np.ndarray:
    if path.suffix == ".npy":
        arr = np.load(path)
    elif path.suffix in (".pt", ".pth"):
        arr = torch.load(path, map_location="cpu").float().numpy()
    else:
        arr = np.fromfile(path, dtype=np.float32)
        if expected_dim is not None:
            if arr.size % expected_dim != 0:
                raise ValueError(f"حجم {path} ({arr.size} float32) لا يقبل القسمة على dim={expected_dim}")
            arr = arr.reshape(-1, expected_dim)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return np.ascontiguousarray(arr, dtype=np.float64)


def run_hf(args):
    model_dir = Path(args.model_dir)
    img_path = Path(args.image)
    if not img_path.is_file():
        make_asymmetric_image(img_path, args.width, args.height)
    img = Image.open(img_path).convert("RGB")
    target_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]

    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    proc = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    raw_inputs = proc.image_processor(images=img, return_tensors="pt")
    tensors = load_vision_tensors(model_dir, target_dtype)

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(target_dtype)
    try:
        vt = MuseGlimmerVisionModel(cfg.vision_config)
    finally:
        torch.set_default_dtype(prev_dtype)
    strip_and_load(vt, tensors, ("model.vision_tower.", "vision_tower."), "vision_tower")

    with torch.device("meta"):
        full = MuseGlimmerForConditionalGeneration(cfg)
    holder = resolve_vision_holder(full)
    holder.vision_tower = vt
    strip_and_load(holder.vision_adapter, tensors, ("model.vision_adapter.", "vision_adapter."), "vision_adapter")
    strip_and_load(holder.vision_projection, tensors, ("model.vision_projection.", "vision_projection."), "vision_projection")

    active_attrs = ["vision_tower", "vision_adapter", "vision_projection"]
    if hasattr(holder, "perception_emb_norm"):
        pn = holder.perception_emb_norm
        print(f"[INFO] perception_emb_norm class={type(pn).__name__} state_keys={list(pn.state_dict().keys())}")
        strip_and_load(pn, tensors, ("model.perception_emb_norm.", "perception_emb_norm."), "perception_emb_norm")
        active_attrs.append("perception_emb_norm")

    for attr in active_attrs:
        sub = getattr(holder, attr)
        meta_items = [f"p:{n}" for n, p in sub.named_parameters() if p.device.type == "meta"] + \
                     [f"b:{n}" for n, b in sub.named_buffers() if b.device.type == "meta"]
        if meta_items:
            raise RuntimeError(f"[{attr}] عناصر ما زالت على meta: {meta_items}")
        sub.to(device=args.device)
        sub.eval()

    fn = getattr(holder, "get_image_features", None) or getattr(full, "get_image_features")
    sig_params = set(inspect.signature(fn).parameters.keys())
    call_kwargs = {
        k: (v.to(device=args.device, dtype=target_dtype) if v.is_floating_point() else v.to(device=args.device))
        for k, v in raw_inputs.items()
        if k in sig_params and torch.is_tensor(v)
    }

    captured = {}
    hk = holder.vision_projection.register_forward_hook(lambda _m, _i, o: captured.setdefault("pre_norm", o.detach()))
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    try:
        with torch.inference_mode():
            out = fn(**call_kwargs)
    finally:
        hk.remove()
    if args.device.startswith("cuda"):
        print(f"[INFO] peak_cuda_mem_mib={torch.cuda.max_memory_allocated() / 1048576:.1f}")

    out_path = Path(args.out)
    post_arr = save_tensor_stats(unwrap_tensor(out), out_path, "HF_post_norm")
    if "pre_norm" in captured:
        pre_path = out_path.with_name(out_path.stem + "_prenorm" + out_path.suffix)
        pre_t = captured["pre_norm"]
        if pre_t.ndim == 3 and pre_t.shape[0] == 1:
            pre_t = pre_t[0]
        pre_arr = save_tensor_stats(pre_t, pre_path, "HF_pre_norm (vision_projection)")
        compare_arrays(pre_arr, post_arr, "pre_norm", "post_norm", None)

    if args.compare_with:
        compare_arrays(post_arr, load_array(Path(args.compare_with), post_arr.shape[-1]), "HF", "REF", args.grid_hw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["run-hf", "compare"], required=True)
    ap.add_argument("--model-dir", default="/run/media/user/DATA/muse-glimmer-1.5-safetensors")
    ap.add_argument("--image", default="/tmp/mg_test_asym_896x672.png")
    ap.add_argument("--width", type=int, default=896)
    ap.add_argument("--height", type=int, default=672)
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="/tmp/mg_hf_bf16.f32")
    ap.add_argument("--compare-with", default=None)
    ap.add_argument("--hf", default=None)
    ap.add_argument("--mmproj", default=None)
    ap.add_argument("--dim", type=int, default=6656)
    ap.add_argument("--grid-hw", default=None)
    args = ap.parse_args()

    if args.mode == "run-hf":
        run_hf(args)
    else:
        if not (args.hf and args.mmproj):
            ap.error("--mode compare يتطلب --hf و--mmproj")
        compare_arrays(
            load_array(Path(args.hf), args.dim),
            load_array(Path(args.mmproj), args.dim),
            Path(args.hf).name,
            Path(args.mmproj).name,
            args.grid_hw,
        )


if __name__ == "__main__":
    main()
