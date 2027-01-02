import copy, gc
from pathlib import Path
import numpy as np, torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.models.muse_glimmer import MuseGlimmerVisionModel

A = Path("/run/media/user/DATA/ai-models/muse-glimmer-1.5/parity-dumps-2026-12-31")
MODEL_DIR = Path("/run/media/user/DATA/muse-glimmer-1.5-safetensors")
SHARD12 = MODEL_DIR / "model-00012-of-00012.safetensors"

def mstats(a, b, mask):
    a64, b64 = a.astype(np.float64)[mask], b.astype(np.float64)[mask]
    if len(a64) == 0:
        return 0, float("nan"), float("nan"), float("nan"), float("nan")
    g = float(np.dot(a64.ravel(), b64.ravel()) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-30))
    tc = np.sum(a64 * b64, axis=1) / (np.linalg.norm(a64, axis=1) * np.linalg.norm(b64, axis=1) + 1e-30)
    return len(a64), g, float(np.median(tc)), float(np.percentile(tc, 1)), float(tc.min())

def regime_report(lbl, a, b):
    la = np.linalg.norm(a.astype(np.float64), axis=1)
    lb = np.linalg.norm(b.astype(np.float64), axis=1)
    m_lo = (la < 5.0) & (lb < 5.0)
    m_hi = (la >= 10.0) & (lb >= 10.0)
    m_fl = ((la >= 10.0) & (lb < 5.0)) | ((la < 5.0) & (lb >= 10.0))
    m_md = ~(m_lo | m_hi | m_fl)
    print(f"\n[{lbl}] high_cnt: A={int((la>=10).sum())} B={int((lb>=10).sum())}")
    for tag, m in [("both_low (<5)", m_lo), ("both_high (>=10)", m_hi), ("flipped", m_fl), ("mid (5..10)", m_md)]:
        n, g, p50, p01, mn = mstats(a, b, m)
        print(f" {tag:18s} n={n:4d} gcos={g:.6f} p50={p50:.5f} p01={p01:.5f} min={mn:.5f}")

fp_t = np.fromfile(A / "lnpost_fp32_tanh.f32", np.float32).reshape(3072, 1536)
q8_a = np.fromfile(A / "lnpost_q8w_actq8_all.f32", np.float32).reshape(3072, 1536)
nf = np.fromfile(A / "cb_nofa" / "after_inv_perm.bin", np.float32).reshape(3072, 1536)
fa = np.fromfile(A / "cb_fa" / "after_inv_perm.bin", np.float32).reshape(3072, 1536)

regime_report("fp32_tanh vs NOFA", fp_t, nf)
regime_report("NOFA vs FA", nf, fa)
regime_report("fp32_tanh vs q8w_actq8_all", fp_t, q8_a)
regime_report("q8w_actq8_all vs NOFA", q8_a, nf)

cfg = AutoConfig.from_pretrained(str(MODEL_DIR), local_files_only=True)
vc = cfg.vision_config
proc = AutoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
inp = proc.image_processor(images=Image.open(A / "mg_test_asym_896x672.png").convert("RGB"), return_tensors="pt")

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

def run_probe(noise_std=0.0):
    cap = {}
    hooks = []
    def _pre(_m, i):
        x = i[0]
        if noise_std == 0.0:
            cap["posemb"] = x.detach().float().cpu().contiguous().reshape(3072, 1536).numpy()
            return None
        g = torch.Generator(device=x.device).manual_seed(0)
        n = torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype) * noise_std
        return (x + n, *i[1:])
    hooks.append(vt.ln_pre.register_forward_pre_hook(_pre))
    if noise_std == 0.0:
        def _l49(_m, _i, o):
            t = o[0] if isinstance(o, (tuple, list)) else o
            cap["l49"] = t.detach().float().cpu().contiguous().reshape(3072, 1536).numpy()
            return None
        hooks.append(blocks[49].register_forward_hook(_l49))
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

c0 = run_probe(0.0)
pos_nf = np.fromfile(A / "cb_nofa" / "after_posemb.bin", np.float32).reshape(3072, 1536)
d_pos = pos_nf.astype(np.float64) - c0["posemb"].astype(np.float64)
rel_pos = float(np.linalg.norm(d_pos) / (np.linalg.norm(c0["posemb"].astype(np.float64)) + 1e-30))
print(f"\nFP32 after_posemb vs cb_nofa: max_abs={np.abs(d_pos).max():.4e} rel={rel_pos:.4e}")

l49 = c0["l49"]
print("L49_out probe (tok, L49_l2, L49_ch1082, L49_ch1265, lnpost_fp32_l2, lnpost_nofa_l2):")
for idx in (0, 1260, 1064, 1262, 26, 1312):
    print(f" tok={idx:4d} l49_l2={np.linalg.norm(l49[idx]):10.1f} ch1082={l49[idx,1082]:10.1f} ch1265={l49[idx,1265]:10.1f} post_fp={np.linalg.norm(fp_t[idx]):5.2f} post_nf={np.linalg.norm(nf[idx]):5.2f}")

print("\nPerturbation cliff on FP32(tanh) ln_pre input:")
for std in (3e-4, 1e-3, 3e-3):
    cn = run_probe(std)["post"]
    la = np.linalg.norm(fp_t.astype(np.float64), axis=1)
    lb = np.linalg.norm(cn.astype(np.float64), axis=1)
    fl = int((((la >= 10) & (lb < 5)) | ((la < 5) & (lb >= 10))).sum())
    _, g, p50, p01, mn = mstats(fp_t, cn, np.ones(3072, dtype=bool))
    print(f" noise={std:.0e} gcos={g:.6f} p50={p50:.5f} p01={p01:.5f} min={mn:.5f} flips={fl}")
