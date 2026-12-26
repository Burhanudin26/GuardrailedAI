"""Cek kesiapan benchmark: model (lokal/cache), adapter, dataset, token.

    python benchmark_multi/check_models.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import benchlib as B
from download_models import REPOS, complete

ok_all = True

print("=== MODEL ===")
for key, m in B.MODELS.items():
    srcs = B._model_sources(key)
    local = next((s for s in srcs if Path(s).is_dir()), None)
    repo = m["hf"]
    cached = complete(repo)
    status = "LOKAL" if local else ("HF-CACHE" if cached else "BELUM ADA")
    if local:
        # verifikasi shard lengkap
        d = Path(local)
        idx = d / "model.safetensors.index.json"
        if idx.exists():
            wm = json.loads(idx.read_text(encoding="utf-8")).get("weight_map", {})
            missing = [f for f in set(wm.values()) if not (d / f).exists()]
            if missing:
                status = f"LOKAL (kurang {len(missing)} shard)"
                ok_all = False
    if status == "BELUM ADA":
        ok_all = False
    ad = ""
    if m.get("adapter"):
        try:
            ad = f" | adapter={B.adapter_path(key).name}"
        except Exception:
            ad = " | adapter=TIDAK ADA"
            ok_all = False
    print(f"  {key:16s} {m['label']:46s} {status}{ad}")
    if status.startswith("LOKAL") and "kurang" not in status:
        print(f"               path: {local}")

print("\n=== DATASET ===")
for key in ("fiscaai_top200",):
    d = B.DATASETS[key]
    t = HERE / "data" / d["test"]
    f = HERE / "data" / d["fewshot"]
    ok = t.exists() and f.exists()
    ok_all &= ok
    n = 0
    if t.exists():
        import pandas as pd
        n = len(pd.read_csv(t, usecols=["gold"]))
    status = f"test={n:4d} baris | few-shot={'OK' if f.exists() else 'TIDAK'}"
    if not ok:
        status += " (jalankan: python benchmark_multi/build_data_bench.py)"
    print(f"  {key:16s} {status}")

print("\n=== TOKEN HF ===")
tok = Path.home() / ".cache" / "huggingface" / "token"
print("  tersimpan:", tok.exists(), "|", tok if tok.exists() else "")

print("\n=== REPO ===")
for k, (repo, gb, gated) in REPOS.items():
    siap = complete(repo) or complete(repo, dest=HERE.parent / "models")
    print(f"  {k:8s} {repo:45s} ~{gb} GB | gated={gated} | siap={siap}")

print("\n=== RAG ===")
tax = HERE / "data" / "icd10cm_top1000.csv"
if tax.exists():
    import pandas as pd
    n = len(pd.read_csv(tax, usecols=["code"]))
    print(f"  taksonomi: {n} kode | {tax}")
    ok_all &= (n == 1000)
else:
    print("  taksonomi: TIDAK ADA (jalankan build_taxonomy_index.py)")
    ok_all = False
for mod in ("rank_bm25", "sentence_transformers"):
    try:
        __import__(mod)
        print(f"  dependensi {mod}: OK")
    except Exception:
        print(f"  dependensi {mod}: TIDAK ADA (pip install -r requirements-rag.txt)")
        ok_all = False

print("\nRINGKAS:", "SIAP" if ok_all else "ADA YANG BELUM SIAP (lihat baris BELUM ADA/kurang)")
