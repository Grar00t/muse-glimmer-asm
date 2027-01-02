import copy, gc
from pathlib import Path
import numpy as np, torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.models.muse_glimmer import MuseGlimmerVisionModel

ARCHIVE = Path("/run/media/user/DATA/ai-models/muse-glimmer-1.5/parity-dumps-2026-12-31")
MODEL_DIR = Path("/run/media/user/DATA/muse-glimmer-1.5-safetensors")
SHARD12 = MODEL_DIR / "model-00012-of-00012.safetensors"

cfg = AutoConfig.from_pretrained(str(MODEL_DIR), local_files_only=True)
vc = cfg.vision_config
print("VISION_CFG:", {k: getattr(vc, k, None) for k in ("hidden_act", "layer_norm_eps", "num_hidden_layers", "hidden_size", "num_attention_heads", "rope_theta")})

proc = AutoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
inp = proc.image_processor(images=Image.open(ARCHIVE / "mg_test_asym_896x672.png").convert("RGB"), return_tensors="pt")

def load_vt(dtype):
    tiny = copy.deepcopy(vc); tiny.num_hidden_layers = 0
    vt_tiny = MuseGlimmerVisionModel(tiny); rot = vt_tiny.rotary_emb; del vt_tiny
    with torch.device("meta"):
        vt = MuseGlimmerVisionModel(vc)
    vt.rotary_emb = rot
    sd = {}
    with safe_open(str(SHARD12), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("model.vision_tower."):
                sd[k.removeprefix("model.vision_tower.")] = f.get_tensor(k).to(dtype)
    vt.load_state_dict(sd, strict=True, assign=True); sd.clear(); del sd; gc.collect()
    return vt.to("cuda").eval()

def find_blocks(vt):
    for n, m in vt.named_modules():
        if isinstance(m, torch.nn.ModuleList) and len(m) == vc.num_hidden_layers:
            return n, m
    raise RuntimeError("No ModuleList of length num_hidden_layers")

def metrics(a, b):
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    gcos = float(np.dot(a64.ravel(), b64.ravel()) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-30))
    tcos = np.sum(a64 * b64, axis=1) / (np.linalg.norm(a64, axis=1) * np.linalg.norm(b64, axis=1) + 1e-30)
    return gcos, float(np.median(tcos)), float(np.percentile(tcos, 1)), float(tcos.min())

def run_pass(vt, dtype, noise_std=0.0, ref=None):
    _, blocks = find_blocks(vt)
    out_map, res = {}, {}
    hooks = []
    if noise_std > 0:
        def _add_noise(_m, i):
            x = i[0]
            g = torch.Generator(device=x.device).manual_seed(0)
            n = torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype) * noise_std
            return (x + n, *i[1:])
        hooks.append(vt.ln_pre.register_forward_pre_hook(_add_noise))
    for idx, blk in enumerate(blocks):
        def _mk(i):
            def _h(_m, _i, o):
                t = o[0] if isinstance(o, (tuple, list)) else o
                arr = t.detach().float().cpu().contiguous().reshape(3072, 1536).numpy()
                if ref is None:
                    out_map[i] = arr
                else:
                    res[i] = metrics(ref[i], arr)
                return None
            return _h
        hooks.append(blk.register_forward_hook(_mk(idx)))
    post_holder = {}
    def _post(_m, _i, o):
        t = o[0] if isinstance(o, (tuple, list)) else o
        post_holder["post"] = t.detach().float().cpu().contiguous().reshape(3072, 1536).numpy()
        return None
    hooks.append(vt.ln_post.register_forward_hook(_post))
    try:
        with torch.inference_mode():
            vt(pixel_values=inp["pixel_values"].to("cuda", dtype), grid_thw=inp["image_grid_thw"].to("cuda"))
    finally:
        for hk in hooks:
            hk.remove()
    return out_map, res, post_holder["post"]

vt32 = load_vt(torch.float32)
ref_acts, _, fp32_post = run_pass(vt32, torch.float32, noise_std=0.0, ref=None)
_, res_noise, noise_post = run_pass(vt32, torch.float32, noise_std=1e-4, ref=ref_acts)
del vt32; torch.cuda.empty_cache(); gc.collect()

vt16 = load_vt(torch.bfloat16)
_, res_bf16, bf16_post = run_pass(vt16, torch.bfloat16, noise_std=0.0, ref=ref_acts)
del vt16; torch.cuda.empty_cache(); gc.collect()

print("\nlayer | FP32+1e-4 (gcos / p50 / p01 / min)      | BF16 (gcos / p50 / p01 / min)")
show = {0, 1, 2, 3, 5, 10, 15, 20, 25, 30, 35, 40, 45, 48, 49}
drops = [(res_bf16[i - 1][0] - res_bf16[i][0], i) for i in range(1, vc.num_hidden_layers)]
worst_drop, worst_i = max(drops)
show.add(worst_i)
for i in sorted(show):
    n_m, b_m = res_noise[i], res_bf16[i]
    print(f"L{i:02d}   | {n_m[0]:.6f} / {n_m[1]:.5f} / {n_m[2]:.5f} / {n_m[3]: .5f} | {b_m[0]:.6f} / {b_m[1]:.5f} / {b_m[2]:.5f} / {b_m[3]: .5f}")
print(f"MAX_SINGLE_LAYER_BF16_DROP: L{worst_i:02d} (delta_gcos={worst_drop:.6f})")

inv_fa = np.fromfile(ARCHIVE / "cb_fa" / "after_inv_perm.bin", np.float32).reshape(3072, 1536)
inv_nf = np.fromfile(ARCHIVE / "cb_nofa" / "after_inv_perm.bin", np.float32).reshape(3072, 1536)
print("\nln_post (3072x1536) vs FP32:")
for lbl, arr in [("FP32+1e-4", noise_post), ("HF_BF16", bf16_post), ("MMPROJ_CUDA_NOFA", inv_nf), ("MMPROJ_CUDA_FA", inv_fa)]:
    g, p50, p01, mn = metrics(fp32_post, arr)
    print(f"{lbl:20s} gcos={g:.6f} p50={p50:.5f} p01={p01:.5f} min={mn:.5f}")
