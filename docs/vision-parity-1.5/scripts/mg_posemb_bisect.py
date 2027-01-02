import copy, inspect
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.models.muse_glimmer import MuseGlimmerVisionModel
from transformers.models.muse_glimmer.modeling_muse_glimmer import get_vision_window_index

A = Path("/run/media/user/DATA/ai-models/muse-glimmer-1.5/parity-dumps-2026-12-31")
MODEL_DIR = Path("/run/media/user/DATA/muse-glimmer-1.5-safetensors")
SHARD12 = MODEL_DIR / "model-00012-of-00012.safetensors"

cfg = AutoConfig.from_pretrained(str(MODEL_DIR), local_files_only=True)
vc = cfg.vision_config
keys = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "patch_size", "pos_emb_height", "pos_emb_width", "max_position_embeddings", "rope_theta", "use_ij_pos_encoding", "hidden_act", "layer_norm_eps")
print("VISION_CONFIG_AUDIT:", {k: getattr(vc, k, None) for k in keys})
print("LAYER_TYPES_COUNTS:", {t: vc.layer_types.count(t) for t in set(vc.layer_types)} if hasattr(vc, "layer_types") else None)

proc = AutoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
im = Image.open(A / "mg_test_asym_896x672.png").convert("RGB")
inp = proc.image_processor(images=im, return_tensors="pt")

tiny = copy.deepcopy(vc); tiny.num_hidden_layers = 0
vt = MuseGlimmerVisionModel(tiny)
sd = {}
with safe_open(str(SHARD12), framework="pt", device="cpu") as f:
    for k in f.keys():
        if k.startswith(("model.vision_tower.patch_embedder.", "model.vision_tower.ln_pre.")):
            sd[k.removeprefix("model.vision_tower.")] = f.get_tensor(k).to(torch.float32)

print("LOADED_TENSORS:", len(sd))
load_res = vt.load_state_dict(sd, strict=False, assign=True)
print("LOAD_MISSING:", load_res.missing_keys)
print("LOAD_UNEXPECTED:", load_res.unexpected_keys)
vt.eval()

print("\n### MuseGlimmerVisionPatchEmbedder source:")
print(inspect.getsource(type(vt.patch_embedder)))

pos_nf = np.fromfile(A / "cb_nofa" / "after_posemb.bin", np.float32).reshape(3072, 1536)
sp_nf = np.fromfile(A / "cb_nofa" / "after_sp_perm.bin", np.float32).reshape(3072, 1536)

with torch.inference_mode():
    pv = inp["pixel_values"].to(torch.float32)
    grid = inp["image_grid_thw"]
    hf_posemb = vt.patch_embedder(pv, grid).reshape(3072, 1536)
    hf_np = hf_posemb.numpy().astype(np.float64)
    nf_np = pos_nf.astype(np.float64)
    d_base = hf_np - nf_np
    print(f"\n### BASELINE HF_vs_GGML: max_abs={np.abs(d_base).max():.5e} mean_abs={np.abs(d_base).mean():.5e} rel={np.linalg.norm(d_base)/(np.linalg.norm(nf_np)+1e-30):.5e}")

    print("\n### after_sp_perm.bin alignment:")
    try:
        w_idx, _ = get_vision_window_index(grid, spatial_merge_size=vt.spatial_merge_size, window_size=vt.window_size, patch_size=vt.patch_size)
        t_pos = torch.from_numpy(pos_nf)
        ln_pos = vt.ln_pre(t_pos)
        for lbl, arr in [("t_pos", t_pos.numpy()), ("t_pos[w_idx]", t_pos[w_idx].numpy()), ("ln_pre(t_pos)", ln_pos.numpy()), ("ln_pre(t_pos)[w_idx]", ln_pos[w_idx].numpy())]:
            d = sp_nf.astype(np.float64) - arr.astype(np.float64)
            print(f" {lbl:22s} max_abs={np.abs(d).max():.5e} rel={np.linalg.norm(d)/(np.linalg.norm(arr.astype(np.float64))+1e-30):.5e}")
    except Exception as e:
        print("SP_PERM_CHECK_ERR:", repr(e))

    pe_h = int(getattr(vc, "pos_emb_height", 32) or 32)
    pe_w = int(getattr(vc, "pos_emb_width", 32) or 32)
    hid = int(getattr(vc, "hidden_size", 1536))
    pe_param = next((p for _, p in vt.patch_embedder.named_parameters() if p.numel() == pe_h * pe_w * hid), None)
    if pe_param is None:
        print("\nNO_PE_PARAM:", [(n, tuple(p.shape)) for n, p in vt.patch_embedder.named_parameters()])
    else:
        orig_pe = pe_param.detach().clone()
        pe_param.zero_()
        no_pe_hf = vt.patch_embedder(pv, grid).reshape(3072, 1536)
        pe_param.copy_(orig_pe)
        pe_grid = orig_pe.reshape(pe_h, pe_w, hid).permute(2, 0, 1).unsqueeze(0)
        print(f"\n### pos_embed interpolation sweep (bias preserved, pe_grid={pe_h}x{pe_w}):")
        for mode in ("bilinear", "bicubic"):
            for ac in (False, True):
                for aa in (False, True):
                    try:
                        interp_hw = F.interpolate(pe_grid, size=(48, 64), mode=mode, align_corners=ac, antialias=aa)[0].permute(1, 2, 0)
                        interp_tr = F.interpolate(pe_grid.transpose(2, 3), size=(48, 64), mode=mode, align_corners=ac, antialias=aa)[0].permute(1, 2, 0)
                        interp_sw = F.interpolate(pe_grid, size=(64, 48), mode=mode, align_corners=ac, antialias=aa)[0].permute(1, 2, 0)
                    except Exception as e:
                        print(f" {mode:8s} ac={str(ac):5s} aa={str(aa):5s} ERR={e}")
                        continue
                    cands = [
                        ("hw_raster", interp_hw.reshape(3072, 1536)),
                        ("hw_merge2", interp_hw.reshape(24, 2, 32, 2, 1536).permute(0, 2, 1, 3, 4).reshape(3072, 1536)),
                        ("tr_raster", interp_tr.reshape(3072, 1536)),
                        ("tr_merge2", interp_tr.reshape(24, 2, 32, 2, 1536).permute(0, 2, 1, 3, 4).reshape(3072, 1536)),
                        ("swap_flat", interp_sw.reshape(3072, 1536)),
                        ("swap_merge2", interp_sw.reshape(32, 2, 24, 2, 1536).permute(0, 2, 1, 3, 4).reshape(3072, 1536)),
                    ]
                    for ord_lbl, pe_ord in cands:
                        cand_np = (no_pe_hf + pe_ord).numpy().astype(np.float64)
                        d_gg = cand_np - nf_np
                        d_hf = cand_np - hf_np
                        print(f" {mode:8s} ac={str(ac):5s} aa={str(aa):5s} {ord_lbl:11s} -> vs_ggml max={np.abs(d_gg).max():.5e} mean={np.abs(d_gg).mean():.5e} | vs_hf max={np.abs(d_hf).max():.5e}")
