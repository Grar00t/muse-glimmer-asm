import copy, gc, inspect
from pathlib import Path
import numpy as np, torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.models.muse_glimmer import MuseGlimmerVisionModel

A = Path("/run/media/user/DATA/ai-models/muse-glimmer-1.5/parity-dumps-2026-12-31")
MODEL_DIR = Path("/run/media/user/DATA/muse-glimmer-1.5-safetensors")
SHARD12 = MODEL_DIR / "model-00012-of-00012.safetensors"

cfg = AutoConfig.from_pretrained(str(MODEL_DIR), local_files_only=True)
vc = cfg.vision_config
proc = AutoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
ip = proc.image_processor
print("IMG_PROC:", {k: getattr(ip, k, None) for k in ("image_mean", "image_std", "rescale_factor", "do_rescale", "do_normalize", "patch_size", "temporal_patch_size", "merge_size")})

im = Image.open(A / "mg_test_asym_896x672.png").convert("RGB")
inp = ip(images=im, return_tensors="pt")

tiny = copy.deepcopy(vc); tiny.num_hidden_layers = 0
vt_tiny = MuseGlimmerVisionModel(tiny); rot = vt_tiny.rotary_emb; del vt_tiny
with torch.device("meta"):
    vt = MuseGlimmerVisionModel(vc)
vt.rotary_emb = rot
sd = {}
with safe_open(str(SHARD12), framework="pt", device="cpu") as f:
    for k in f.keys():
        if k.startswith("model.vision_tower."):
            sd[k.removeprefix("model.vision_tower.")] = f.get_tensor(k).to(torch.float32)
vt.load_state_dict(sd, strict=True, assign=True); sd.clear(); del sd; gc.collect()
vt = vt.to("cuda").eval()
blocks = next(m for _, m in vt.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) == vc.num_hidden_layers)
for blk in blocks:
    blk.mlp.act = torch.nn.GELU(approximate="tanh")

print("VT_CHILDREN:", [(n, type(m).__name__) for n, m in vt.named_children()])

pos_nf = np.fromfile(A / "cb_nofa" / "after_posemb.bin", np.float32).reshape(3072, 1536)
sp_nf = np.fromfile(A / "cb_nofa" / "after_sp_perm.bin", np.float32).reshape(3072, 1536)
inv_nf = np.fromfile(A / "cb_nofa" / "after_inv_perm.bin", np.float32).reshape(3072, 1536)
inv_fa = np.fromfile(A / "cb_fa" / "after_inv_perm.bin", np.float32).reshape(3072, 1536)

def metrics(a, b):
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    g = float(np.dot(a64.ravel(), b64.ravel()) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-30))
    tc = np.sum(a64 * b64, axis=1) / (np.linalg.norm(a64, axis=1) * np.linalg.norm(b64, axis=1) + 1e-30)
    la, lb = np.linalg.norm(a64, axis=1), np.linalg.norm(b64, axis=1)
    fl = int((((la >= 10) & (lb < 5)) | ((la < 5) & (lb >= 10))).sum())
    return g, float(np.median(tc)), float(np.percentile(tc, 1)), float(tc.min()), fl

def run(inject_pos=None, cap_sp=False):
    cap = {}
    hooks = []
    def _pre(_m, i):
        x = i[0]
        cap["posemb"] = x.detach().float().cpu().contiguous().reshape(3072, 1536).numpy()
        if inject_pos is not None:
            t = torch.from_numpy(inject_pos).to(device=x.device, dtype=x.dtype).reshape(x.shape)
            return (t, *i[1:])
        return None
    hooks.append(vt.ln_pre.register_forward_pre_hook(_pre))
    if cap_sp:
        def _b0(_m, i):
            cap["blk0_in"] = i[0].detach().float().cpu().contiguous().reshape(3072, 1536).numpy()
            return None
        hooks.append(blocks[0].register_forward_pre_hook(_b0))
    def _post(_m, _i, o):
        t = o[0] if isinstance(o, (tuple, list)) else o
        cap["post"] = t.detach().float().cpu().contiguous().reshape(3072, 1536).numpy()
        return None
    hooks.append(vt.ln_post.register_forward_hook(_post))
    try:
        with torch.inference_mode():
            vt(pixel_values=inp["pixel_values"].to("cuda", torch.float32), grid_thw=inp["image_grid_thw"].to("cuda"))
    finally:
        for hk in hooks:
            hk.remove()
    return cap

c_clean = run(None, cap_sp=True)
c_inj_fp32 = run(pos_nf, cap_sp=True)

d_pos = pos_nf.astype(np.float64) - c_clean["posemb"].astype(np.float64)
tok_max = np.abs(d_pos).max(axis=1).reshape(48, 64)
print(f"\nposemb diff: max_abs={np.abs(d_pos).max():.5e} mean_abs={np.abs(d_pos).mean():.5e} border_max={max(tok_max[0].max(), tok_max[-1].max(), tok_max[:,0].max(), tok_max[:,-1].max()):.5e} inner_max={tok_max[1:-1,1:-1].max():.5e}")
print("posemb row_max (first 8 / last 4):", [round(float(x), 4) for x in tok_max.max(axis=1)[:8]], [round(float(x), 4) for x in tok_max.max(axis=1)[-4:]])
print("posemb col_max (first 8 / last 4):", [round(float(x), 4) for x in tok_max.max(axis=0)[:8]], [round(float(x), 4) for x in tok_max.max(axis=0)[-4:]])

d_sp_clean = sp_nf.astype(np.float64) - c_clean["blk0_in"].astype(np.float64)
d_sp_inj = sp_nf.astype(np.float64) - c_inj_fp32["blk0_in"].astype(np.float64)
print(f"blk0_in vs after_sp_perm (clean): max_abs={np.abs(d_sp_clean).max():.5e} rel={np.linalg.norm(d_sp_clean)/(np.linalg.norm(c_clean['blk0_in'])+1e-30):.5e}")
print(f"blk0_in vs after_sp_perm (inj):   max_abs={np.abs(d_sp_inj).max():.5e} rel={np.linalg.norm(d_sp_inj)/(np.linalg.norm(c_inj_fp32['blk0_in'])+1e-30):.5e}")

def fake_q8(w):
    sh = w.shape
    w2 = w.reshape(-1, 32)
    d = (w2.abs().amax(dim=-1, keepdim=True) / 127.0).to(torch.float16).to(torch.float32)
    q = torch.where(d > 0, torch.round(w2 / d.clamp(min=1e-30)).clamp(-127.0, 127.0), torch.zeros_like(w2))
    return (q * d).reshape(sh)

with torch.no_grad():
    for blk in blocks:
        for m in blk.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.copy_(fake_q8(m.weight))
c_inj_q8 = run(pos_nf, cap_sp=False)

print("\nln_post comparison after injecting cb_nofa/after_posemb.bin:")
for lbl, a, b in [
    ("clean_fp32 vs NOFA", c_clean["post"], inv_nf),
    ("inj_fp32 vs NOFA", c_inj_fp32["post"], inv_nf),
    ("inj_q8w vs NOFA", c_inj_q8["post"], inv_nf),
    ("inj_fp32 vs FA", c_inj_fp32["post"], inv_fa),
    ("inj_q8w vs FA", c_inj_q8["post"], inv_fa),
    ("clean_fp32 vs inj_fp32", c_clean["post"], c_inj_fp32["post"]),
]:
    g, p50, p01, mn, fl = metrics(a, b)
    print(f"{lbl:26s} gcos={g:.6f} p50={p50:.5f} p01={p01:.5f} min={mn:.5f} flips={fl}")

print("\n--- VT pos_embed / forward snippet ---")
for mname in ("embeddings", "pos_embed", "interpolate_pos_encoding", "forward"):
    fn = getattr(vt, mname, None)
    if fn is not None:
        print(f"### {mname}:")
        print("\n".join(inspect.getsource(fn).splitlines()[:45]))
