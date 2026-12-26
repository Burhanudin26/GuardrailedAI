"""Unduh bobot model benchmark ke cache Hugging Face.

    python download_models.py --models mistral qwen phi4
    python download_models.py --models openbiollm biomistral
    python download_models.py --models medgemma meditron3   # gated: accept terms dulu
    python download_models.py --check

Llama: repo resmi `meta-llama/Llama-3.1-8B-Instruct` (gated).
MedGemma & Meditron3 juga gated: login dengan akun yang sudah menyetujui terms repo.
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPOS = {
    "mistral": ("mistralai/Mistral-7B-Instruct-v0.3", 13.5, False),
    "qwen": ("Qwen/Qwen2.5-7B-Instruct", 15.2, False),
    "llama": ("meta-llama/Llama-3.1-8B-Instruct", 16.1, True),
    "phi4": ("microsoft/Phi-4-mini-instruct", 7.6, False),
    "medgemma": ("google/medgemma-4b-it", 8.0, True),
    "openbiollm": ("aaditya/Llama3-OpenBioLLM-8B", 16.0, False),
    "biomistral": ("BioMistral/BioMistral-7B-DARE", 14.5, False),
    "meditron3": ("EPFLiGHT/Meditron3-8B", 16.0, True),
}
PATTERNS = ["*.json", "*.safetensors", "*.bin", "*.model", "*.txt",
            "tokenizer*", "*.jinja"]


def cache_dir(repo):
    return Path.home() / ".cache" / "huggingface" / "hub" / ("models--" + repo.replace("/", "--"))


LOCAL_MODELS = Path(__file__).resolve().parent.parent / "models"


def complete(repo, dest=None):
    """True bila semua shard bobot tersedia (folder --dest diutamakan, lalu cache HF)."""
    if dest:
        d = Path(dest) / repo.split("/")[-1]
        for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            idx = d / name
            if not idx.exists():
                continue
            wm = json.loads(idx.read_text(encoding="utf-8")).get("weight_map", {})
            files = set(wm.values())
            return bool(files) and all((d / f).exists() for f in files)
        if list(d.glob("*.safetensors")) or list(d.glob("*.bin")):
            return True
    for snap in (cache_dir(repo) / "snapshots").glob("*") if (cache_dir(repo) / "snapshots").exists() else []:
        found_idx = False
        for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json",
                     "models.safetensors.index.json"):
            idx = snap / name
            if not idx.exists():
                continue
            found_idx = True
            wm = json.loads(idx.read_text(encoding="utf-8")).get("weight_map", {})
            if wm and all((snap / f).exists() for f in set(wm.values())):
                return True
        if found_idx:
            continue
        if list(snap.glob("*.safetensors")) or list(snap.glob("*.bin")):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["mistral", "qwen", "phi4"])
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dest", default=None,
                    help="unduh ke folder lokal mis. models/ (opsional)")
    args = ap.parse_args()
    keys = list(REPOS) if "all" in args.models else args.models

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("huggingface_hub tidak ada. pip install huggingface_hub")

    total = 0.0
    for k in keys:
        if k not in REPOS:
            print("tidak dikenal:", k); continue
        repo, gb, gated = REPOS[k]
        ok = complete(repo, args.dest) if args.dest else (complete(repo) or complete(repo, LOCAL_MODELS))
        print(f"{k:8s} {repo:45s} cached={'YA' if ok else 'TIDAK'} | ~{gb} GB | butuh_token={gated}")
        if args.check or ok:
            continue
        try:
            kw = dict(repo_id=repo, allow_patterns=PATTERNS, ignore_patterns=["original/*"],
                      token=args.token or os.environ.get("HF_TOKEN"))
            if args.dest:
                kw["local_dir"] = str(Path(args.dest) / repo.split("/")[-1])
            p = snapshot_download(**kw)
            print("  ok:", p)
            total += gb
        except Exception as e:
            print("  GAGAL:", type(e).__name__, str(e)[:200])
            if gated:
                print("  -> buka halaman repo di Hugging Face, login sebagai akun pemilik token,\n"
                      "     lalu klik 'Agree/Request access' (gated).")
    if total and not args.check:
        print(f"\nTotal unduhan: ~{total:.1f} GB")


if __name__ == "__main__":
    main()
