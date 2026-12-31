#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = os.environ.get("MG_REPO", "meta-models/Muse-Glimmer-1.5-30B")
MODEL_DIR = Path(os.environ.get("MG_MODEL_DIR", "/run/media/user/DATA/muse-glimmer-1.5-safetensors"))
MMPROJ_PATH = Path(os.environ.get("MG_MMPROJ", "/run/media/user/DATA/ai-models/muse-glimmer-1.5/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"))
GGUF_REPO = os.environ.get("GGUF_REPO", "").strip()
SHA_RECEIPT = Path("/tmp/muse-glimmer-1.5-all12.sha256")
SEARCH_ROOTS = [
    Path("/run/media/user/DATA"),
    Path("/home/user/Projects"),
    Path("/workspace"),
]
WANTED_EXT = {".safetensors", ".json", ".txt", ".jinja", ".model", ".tiktoken"}

MODEL_DIR.mkdir(parents=True, exist_ok=True)
api = HfApi()
print(f"[STEP 1] checking repo: {REPO_ID} -> {MODEL_DIR}")
info = api.repo_info(repo_id=REPO_ID, repo_type="model", files_metadata=True)

remote_files = {}
for s in info.siblings:
    fn = s.rfilename
    if Path(fn).suffix.lower() in WANTED_EXT:
        remote_files[fn] = (s.size, s.lfs.get("sha256") if isinstance(s.lfs, dict) else getattr(s.lfs, "sha256", None))

def find_local_match(name: str, expected_size: int | None) -> Path | None:
    target_name = Path(name).name
    for root in SEARCH_ROOTS:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            # تجنب مسح مجلدات .cache/git/venv الضخمة
            dirnames[:] = [d for d in dirnames if d not in (".cache", ".git", "node_modules", "__pycache__", ".venv", "niyah-venv")]
            if target_name in filenames:
                cand = Path(dirpath) / target_name
                if cand.resolve() == (MODEL_DIR / name).resolve():
                    continue
                if expected_size is None or cand.stat().st_size == expected_size:
                    return cand
    return None

missing, downloaded, linked, ok_count = [], [], [], 0
for fn in sorted(remote_files):
    exp_size, _ = remote_files[fn]
    dst = MODEL_DIR / fn
    if dst.is_file() and (exp_size is None or dst.stat().st_size == exp_size):
        ok_count += 1
        continue
    alt = find_local_match(fn, exp_size)
    if alt is not None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        try:
            os.symlink(alt, dst)
            print(f"[LINKED] {fn} -> {alt}")
            linked.append(fn)
            continue
        except OSError as e:
            print(f"[WARN] symlink failed for {fn} ({e}); falling back to download")
    missing.append(fn)
    print(f"[DOWNLOADING] {fn} (expected_size={exp_size})")
    hf_hub_download(repo_id=REPO_ID, filename=fn, local_dir=str(MODEL_DIR))
    downloaded.append(fn)

print(f"[SUMMARY] ok={ok_count} linked={len(linked)} downloaded={len(downloaded)} total_wanted={len(remote_files)}")

# مطابقة إيصال SHA-256 المحلي مع بصمات LFS البعيدة دون إعادة قراءة 60GB
if SHA_RECEIPT.is_file():
    print(f"\n[STEP 2] verifying {SHA_RECEIPT} against remote LFS sha256")
    bad = 0
    checked = 0
    for line in SHA_RECEIPT.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        lh, fn = parts
        rem = remote_files.get(fn, (None, None))[1]
        if rem is None:
            print(f"  [NO_REMOTE_OID] {fn}")
            continue
        checked += 1
        if lh == rem:
            print(f"  [OK] {fn}")
        else:
            bad += 1
            print(f"  [DIFF] {fn} local={lh[:12]} remote={rem[:12]}")
    print(f"[LFS_CHECK] checked={checked} bad={bad}")

# فحص مفاتيح perception_emb_norm في model.safetensors.index.json
idx_path = MODEL_DIR / "model.safetensors.index.json"
if idx_path.is_file():
    wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    p_keys = sorted(k for k in wm if "perception" in k.lower())
    print(f"\n[STEP 3] perception_emb_norm keys in index ({len(p_keys)}): {[(k, wm[k]) for k in p_keys]}")

# البحث عن mmproj GGUF
print(f"\n[STEP 4] checking mmproj: {MMPROJ_PATH}")
if MMPROJ_PATH.is_file():
    print(f"[OK] mmproj found: {MMPROJ_PATH} ({MMPROJ_PATH.stat().st_size} bytes)")
else:
    alt_mm = find_local_match(MMPROJ_PATH.name, None)
    if alt_mm is not None:
        print(f"[FOUND_ALT] mmproj at: {alt_mm}")
    elif GGUF_REPO:
        print(f"[DOWNLOADING] {MMPROJ_PATH.name} from {GGUF_REPO}")
        MMPROJ_PATH.parent.mkdir(parents=True, exist_ok=True)
        hf_hub_download(repo_id=GGUF_REPO, filename=MMPROJ_PATH.name, local_dir=str(MMPROJ_PATH.parent))
    else:
        print("[MISSING_MANUAL] لم يُعثر على mmproj محلياً؛ حدّد GGUF_REPO=<owner/repo> إن أردت تحميله.")

# البحث عن llama-mtmd-cli
print("\n[STEP 5] checking llama.cpp mtmd binaries")
found_bins = []
for base in (Path("/home/user/Projects/llama.cpp"), Path("/usr/local/bin")):
    if not base.exists():
        continue
    for dp, dns, fns in os.walk(base):
        if Path(dp).parts.count("llama.cpp") and len(Path(dp).relative_to(base).parts) > 4:
            dns[:] = []
            continue
        for b in ("llama-mtmd-cli", "llama-cli", "llama-server"):
            if b in fns:
                p = Path(dp) / b
                if os.access(p, os.X_OK):
                    found_bins.append(str(p))
print("[OK] binaries:" if found_bins else "[MISSING] no llama-mtmd-cli/llama-cli found", found_bins)
