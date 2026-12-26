"""Verifikasi output RAG: alignment baris, kandidat, timing, dan McNemar.

    python verify_rag.py --models llama31_8b mistral_7b openbiollm_8b
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DATA = HERE / "data"


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "statistic": 0.0, "pvalue": 1.0}
    stat = (abs(b - c) - 1.0) ** 2 / n
    try:
        from scipy.stats import chi2
        p = float(chi2.sf(stat, 1))
    except Exception:
        p = math.erfc(math.sqrt(stat / 2.0))
    return {"b": int(b), "c": int(c), "statistic": float(stat), "pvalue": float(p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["llama31_8b", "mistral_7b", "openbiollm_8b",
                             "qwen25_7b", "phi4_base"])
    ap.add_argument("--reference", default=None,
                    help="CSV zeroshot untuk cek alignment (default: cari otomatis)")
    args = ap.parse_args()

    ref_path = None
    if args.reference:
        ref_path = Path(args.reference)
    else:
        cand = RESULTS / "llama31_8b__fiscaai_top200__zeroshot.csv"
        if cand.exists():
            ref_path = cand
        else:
            found = sorted(RESULTS.glob("*__fiscaai_top200__zeroshot.csv"))
            if found:
                ref_path = found[0]
            else:
                found = sorted(Path('benchmark_multi').glob(
                    "results_archive_*/phi4_ft__fiscaai_top200__zeroshot.csv"))
                if found:
                    ref_path = found[-1]
    if ref_path is None or not ref_path.exists():
        raise SystemExit("reference zeroshot tidak ditemukan; pakai --reference")
    ref = pd.read_csv(ref_path)
    tax = set(pd.read_csv(DATA / "icd10cm_top1000.csv", dtype={"code": str})["code"])
    print(f"reference: {ref_path.name} N={len(ref)}")

    for mk in args.models:
        p = RESULTS / f"{mk}__fiscaai_top200__rag.csv"
        if not p.exists():
            print(f"[{mk}] belum ada {p.name}")
            continue
        d = pd.read_csv(p)
        print(f"\n[{mk}] N={len(d)}")
        assert len(d) == len(ref) == 400, "jumlah baris tidak 400"
        assert d["row_index"].tolist() == list(range(400)), "row_index tidak 0..399"
        assert d["case"].tolist() == ref["case"].tolist(), "case tidak sejajar"
        assert d["gold"].astype(str).tolist() == ref["gold"].astype(str).tolist(), "gold tidak sejajar"
        assert (d["total_latency_ms"] - (d["retrieval_ms"] + d["generation_ms"])).abs().max() < 1e-6
        assert (d["retrieval_ms"] > 0).all() and (d["generation_ms"] > 0).all()
        bad = 0
        for s in d["retrieved_codes"]:
            codes = json.loads(s)
            bad += int(any(c not in tax for c in codes))
        assert bad == 0, f"{bad} baris punya kandidat di luar taksonomi"
        print("  alignment: OK | kandidat dalam taksonomi: OK | timing: OK")

        print(d.head(5)[["row_index", "gold", "pred", "gold_rank", "retrieval_hit",
                         "retrieval_ms", "generation_ms", "total_latency_ms"]].to_string(index=False))

        zp = RESULTS / f"{mk}__fiscaai_top200__zeroshot.csv"
        if zp.exists():
            from benchlib import norm_code
            z = pd.read_csv(zp)
            assert z["case"].tolist() == d["case"].tolist()
            zok = [norm_code(p) == norm_code(g) and norm_code(p) != ""
                   for p, g in zip(z["pred"], z["gold"])]
            rok = [norm_code(p) == norm_code(g) and norm_code(p) != ""
                   for p, g in zip(d["pred"], d["gold"])]
            b = int(sum(1 for a, c in zip(zok, rok) if a and not c))
            c = int(sum(1 for a, c in zip(zok, rok) if not a and c))
            res = {"model": mk, "dataset": "fiscaai_top200", "n": len(d),
                   "zero_exact": float(sum(zok) / len(zok)),
                   "rag_exact": float(sum(rok) / len(rok)),
                   "delta": float(sum(rok) / len(rok) - sum(zok) / len(zok)),
                   **mcnemar(b, c)}
            out = RESULTS / f"mcnemar_{mk}__fiscaai_top200__rag_vs_zeroshot.json"
            out.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(f"  McNemar vs zeroshot: b={b} c={c} p={res['pvalue']:.3g} "
                  f"| delta={res['delta']:+.1%} -> {out.name}")


if __name__ == "__main__":
    main()
