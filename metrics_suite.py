"""Suite metrik evaluasi tambahan untuk Medical Coding LLM.

Melengkapi evaluate.py / recalibrate_eval.py / benchmark.py dengan:
  - normalisasi kode ICD-10 (exact match yang adil)
  - parse-failure rate dan truncation rate (training & inference)
  - valid-code rate 3 level: sintaksis, ruang label, ontologi (opsional)
  - precision/recall/F1 per kode, ringkasan pasangan error teratas
  - Top-3/Top-5 + MRR via teacher forcing (butuh GPU)
  - metrik set-based multi-label: exact set, Jaccard, micro/macro P/R/F1
  - pelaporan per subgrup (panjang note)
  - baseline non-LLM: majority class + TF-IDF/LogReg + probe de-leakage
  - McNemar berpasangan + koreksi Holm
  - agregasi multi-seed (mean +/- std)

Contoh (offline, tanpa GPU):
  python metrics_suite.py --pred base=pred_base_v2.csv --pred ft=pred_ft_v2.csv
  python metrics_suite.py --baseline-train MedicalCodingApp/data_kaggle_train.csv ^
      --baseline-test data_kaggle_test.csv --strip-diagnosis
  python metrics_suite.py --pred ft=pred_ft_v2.csv --seed-files "pred_ft_seed*.csv"

Top-k (butuh GPU):
  python metrics_suite.py --pred ft=pred_ft_v2.csv --topk --topk-adapter medical-coding-llm-v2

Output: metrics_suite_report.json, metrics_per_code.csv
"""
import argparse
import glob
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
except Exception:
    pass

import numpy as np
import pandas as pd

BASE = Path(__file__).parent
from config import MODEL_DIR, KAGGLE_CACHE as CACHE, enable_full_gpu, max_memory  # noqa: E402

PROMPT_TEMPLATE = "Assign the correct ICD or CPT medical code for this case:\n{clinical_note}\nCode:"
CODE_RE = re.compile(r"\b[A-Z]\d{1,3}\.?\w*\b")
SYNTAX_RE = re.compile(r"^[A-Z]\d{2}[A-Z0-9]?(?:[A-Z0-9]{0,2})?(?:\.[A-Z0-9]{1,4})?$")
SEP_RE = re.compile(r"[,;|/]")


def norm(code) -> str:
    """Normalisasi kode: uppercase, buang kutip/titik trailing/spasi internal."""
    s = str(code or "").strip().upper().replace('"', "").replace("'", "")
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".")


def compact(code) -> str:
    """Bentuk tanpa titik untuk cocokkan dengan file ontologi resmi (mis. A00.0 -> A000)."""
    return norm(code).replace(".", "")


def parse_codes(text) -> list:
    """Ambil SEMUA kode dari teks (untuk metrik set-based)."""
    out, seen = [], set()
    for m in CODE_RE.findall(str(text)):
        c = norm(m)
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def split_codes(cell) -> list:
    """Pecah sel gold/pred yang mungkin multi-kode (list atau dipisah separator)."""
    if isinstance(cell, (list, tuple, np.ndarray)):
        parts = [str(x) for x in cell]
    else:
        parts = SEP_RE.split(str(cell))
    out, seen = [], set()
    for p in parts:
        for c in parse_codes(p):
            if c not in seen:
                seen.add(c)
                out.append(c)
    return out


def extract_pred(row) -> tuple:
    """Kode yang diekstrak dari kolom pred, fallback ke raw. Return (codes, failed)."""
    for col in ("pred", "raw"):
        if col in row and pd.notna(row[col]):
            codes = parse_codes(row[col])
            if codes:
                return codes, False
    return [], True


def boot(a, n=5000, seed=42):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float)
    if len(a) == 0:
        return [0.0, 0.0, 0.0]
    v = np.array([a[rng.integers(0, len(a), len(a))].mean() for _ in range(n)])
    return [float(a.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def mcnemar_test(a, b, col):
    from statsmodels.stats.contingency_tables import mcnemar

    w2r = int(((a[col] == 0) & (b[col] == 1)).sum())
    r2w = int(((a[col] == 1) & (b[col] == 0)).sum())
    bw = int(((a[col] == 0) & (b[col] == 0)).sum())
    br = int(((a[col] == 1) & (b[col] == 1)).sum())
    res = mcnemar([[bw, w2r], [r2w, br]], exact=False, correction=True)
    return {"statistic": float(res.statistic), "pvalue": float(res.pvalue),
            "a_wrong_b_right": w2r, "a_right_b_wrong": r2w}


def holm(pvals):
    """Koreksi Holm-Bonferroni; return adjusted p-values urutan input."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        run = max(run, val)
        adj[i] = run
    return adj


def set_metrics(pred_sets, gold_sets) -> dict:
    """Metrik multi-label berbasis himpunan kode."""
    tp = fp = fn = 0
    jac = 0.0
    exact = 0
    label_tp, label_fp, label_fn = Counter(), Counter(), Counter()
    for p, g in zip(pred_sets, gold_sets):
        ps, gs = set(p), set(g)
        tp += len(ps & gs)
        fp += len(ps - gs)
        fn += len(gs - ps)
        union = ps | gs
        jac += (len(ps & gs) / len(union)) if union else 1.0
        exact += int(ps == gs)
        for c in ps & gs:
            label_tp[c] += 1
        for c in ps - gs:
            label_fp[c] += 1
        for c in gs - ps:
            label_fn[c] += 1
    n = max(1, len(pred_sets))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    labels = set(label_tp) | set(label_fp) | set(label_fn)
    p_c, r_c, f_c = [], [], []
    for c in labels:
        p = label_tp[c] / max(1, label_tp[c] + label_fp[c])
        r = label_tp[c] / max(1, label_tp[c] + label_fn[c])
        p_c.append(p)
        r_c.append(r)
        f_c.append(2 * p * r / max(1e-12, p + r))
    macro = (float(np.mean(p_c)), float(np.mean(r_c)), float(np.mean(f_c))) if labels else (0.0, 0.0, 0.0)
    return {"exact_set_match": exact / n, "jaccard_mean": jac / n,
            "precision_micro": prec, "recall_micro": rec, "f1_micro": f1,
            "precision_macro": macro[0], "recall_macro": macro[1], "f1_macro": macro[2]}


def per_code_table(df, name) -> pd.DataFrame:
    from sklearn.metrics import precision_recall_fscore_support

    rows = []
    gold = df["gold_norm"].replace("", "UNKNOWN")
    pred = df["pred_norm"].replace("", "UNKNOWN")
    labels = sorted(set(gold) | set(pred))
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=labels, zero_division=0)
    pred_counts = Counter(pred)
    for i, lab in enumerate(labels):
        rows.append({"model": name, "code": lab, "support": int(s[i]),
                     "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                     "pred_count": int(pred_counts.get(lab, 0))})
    return pd.DataFrame(rows)


def subgroup_table(df) -> dict:
    if "note_chars" not in df or df["note_chars"].nunique() < 3:
        return {}
    try:
        df = df.copy()
        df["bucket"] = pd.qcut(df["note_chars"], 3, labels=["pendek", "sedang", "panjang"])
    except Exception:
        return {}
    out = {}
    for b, g in df.groupby("bucket", observed=True):
        out[str(b)] = {"n": int(len(g)),
                       "exact_norm": float(g["exact_norm"].mean()),
                       "hierarchical": float(g["hierarchical"].mean()),
                       "parse_failure_rate": float(g["parse_failure"].mean())}
    return out


def truncation_stats(notes, tokenizer, max_len_train, max_len_infer) -> dict:
    lens = []
    for note in notes:
        ids = tokenizer(PROMPT_TEMPLATE.format(clinical_note=str(note)),
                        truncation=False, add_special_tokens=True).input_ids
        lens.append(len(ids))
    lens = np.asarray(lens)
    return {"n": int(len(lens)), "mean_tokens": float(lens.mean()),
            "p50_tokens": float(np.percentile(lens, 50)), "p95_tokens": float(np.percentile(lens, 95)),
            "max_tokens": int(lens.max()),
            f"truncation_rate_train_{max_len_train}": float((lens > max_len_train).mean()),
            f"truncation_rate_infer_{max_len_infer}": float((lens > max_len_infer).mean())}


def load_tokenizer(path):
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=False)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        return tok
    except Exception as e:
        print(f"      [PERINGATAN] tokenizer gagal dimuat ({e}); truncation dilewati")
        return None


def resolve_col(df, candidates):
    """Nama kolom pertama yang ada dari daftar kandidat (case/note, code/codes, ...)."""
    low = {str(c).lower(): c for c in df.columns}
    for cand in candidates:
        if cand in low:
            return low[cand]
    return None


def load_pred(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    assert "gold" in df.columns and "pred" in df.columns, f"{path}: butuh kolom gold & pred"
    if "note" not in df.columns and "case" in df.columns:
        df["note"] = df["case"]
    df["gold_norm"] = df["gold"].map(norm)
    extra_gold = df["gold"].map(split_codes) if "gold" in df else None
    extracted = df.apply(lambda r: extract_pred(r), axis=1)
    df["pred_codes"] = [e[0] for e in extracted]
    df["parse_failure"] = [e[1] for e in extracted]
    df["pred_norm"] = df["pred_codes"].map(lambda x: x[0] if x else "")
    df["gold_codes"] = extra_gold
    df["exact_norm"] = df["pred_norm"] == df["gold_norm"]
    if "hierarchical" not in df.columns:
        def _hier(g, p):
            g, p = norm(g), norm(p)
            if not p:
                return 0
            if p == g:
                return 1
            gb, pb = g.split(".")[0], p.split(".")[0]
            if gb != pb:
                return 0
            return int(p.startswith(g) or g.startswith(p))
        df["hierarchical"] = [ _hier(g, p) for g, p in zip(df["gold"], df["pred_norm"]) ]
    if "note" in df.columns:
        df["note_chars"] = df["note"].astype(str).str.len()
    return df


def file_metrics(df, name, label_space=None, ontology=None, tokenizer=None,
                 max_len_train=1024, max_len_infer=2048) -> dict:
    from sklearn.metrics import precision_recall_fscore_support

    gold = df["gold_norm"].replace("", "UNKNOWN")
    pred = df["pred_norm"].replace("", "UNKNOWN")
    mi = precision_recall_fscore_support(gold, pred, average="micro", zero_division=0)
    ma = precision_recall_fscore_support(gold, pred, average="macro", zero_division=0)
    n = len(df)
    out = {
        "n": int(n),
        "exact_raw": float((df["pred"].astype(str).str.upper() == df["gold"].astype(str).str.upper()).mean()),
        "exact_norm": float(df["exact_norm"].mean()),
        "exact_norm_ci95": boot(df["exact_norm"].values),
        "hierarchical": float(df["hierarchical"].mean()),
        "hierarchical_ci95": boot(df["hierarchical"].values),
        "precision_micro": float(mi[0]), "recall_micro": float(mi[1]), "f1_micro": float(mi[2]),
        "precision_macro": float(ma[0]), "recall_macro": float(ma[1]), "f1_macro": float(ma[2]),
        "parse_failure_rate": float(df["parse_failure"].mean()),
    }
    ok = [c for codes in df["pred_codes"] for c in codes]
    if label_space:
        ls, src = set(label_space), "file"
    else:
        ls, src = set(df["gold_norm"]), "test_gold"
    out["label_space_source"] = src
    out["label_space_n"] = len(ls)
    out["valid_syntax_rate"] = float(np.mean([bool(SYNTAX_RE.match(c)) for c in ok])) if ok else 0.0
    out["valid_labelset_rate"] = float(np.mean([c in ls for c in ok])) if ok else 0.0
    out["hallucination_rate"] = 1.0 - out["valid_labelset_rate"] if ok else 1.0
    out["valid_ontology_rate"] = (float(np.mean([compact(c) in ontology for c in ok]))
                                  if (ontology is not None and ok) else None)
    out["set_metrics"] = set_metrics(df["pred_codes"], df["gold_codes"])
    pairs = Counter((g, p) for g, p in zip(df["gold_norm"], df["pred_norm"]) if g != p)
    out["top_error_pairs"] = [{"gold": g, "pred": p, "n": c} for (g, p), c in pairs.most_common(10)]
    sub = subgroup_table(df)
    if sub:
        out["subgroups_note_length"] = sub
    if tokenizer is not None and "note" in df.columns:
        out["truncation"] = truncation_stats(df["note"], tokenizer, max_len_train, max_len_infer)
    return out


def load_label_space(path) -> set:
    """Ruang label dari CSV (kolom code) atau teks (satu kode per baris)."""
    p = Path(path)
    codes = set()
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        col = resolve_col(df, ["code", "codes", "icd", "icd10"]) or df.columns[0]
        for c in df[col].dropna():
            codes.update(split_codes(c))
    else:
        with open(p, encoding="utf-8") as f:
            for line in f:
                codes.update(parse_codes(line))
    return codes


def kaggle_terms() -> list:
    """Daftar nama diagnosis dari cache Kaggle (untuk probe de-leakage)."""
    p = CACHE / "diagnoses.csv"
    if not p.exists():
        return []
    diag = pd.read_csv(p)
    terms = set()
    for d in diag["primary_diagnosis"].dropna().astype(str):
        d = d.replace("_", " ").strip()
        if d and d.lower() != "nan":
            terms.add(d)
    return sorted(terms, key=len, reverse=True)


def strip_terms(text, terms) -> str:
    s = str(text)
    for t in terms:
        s = re.sub(re.escape(t), " ", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()


def baseline_run(train_csv, test_csv, strip_diagnosis=False, terms_extra=None) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import precision_recall_fscore_support

    tr = pd.read_csv(train_csv)
    te = pd.read_csv(test_csv)
    tr_note = resolve_col(tr, ["note", "case", "text", "user"])
    te_note = resolve_col(te, ["note", "case", "text", "user"])
    tr_code = resolve_col(tr, ["code", "codes", "icd", "icd10"])
    te_code = resolve_col(te, ["code", "codes", "icd", "icd10"])
    assert tr_note and tr_code, f"{train_csv}: butuh kolom case/note dan code/codes"
    assert te_note and te_code, f"{test_csv}: butuh kolom case/note dan code/codes"
    tr = tr.dropna(subset=[tr_note, tr_code])
    te = te.dropna(subset=[te_note, te_code])
    tr["code"], te["code"] = tr[tr_code].map(norm), te[te_code].map(norm)
    out = {"config": {"train_csv": str(train_csv), "test_csv": str(test_csv),
                      "train_n": int(len(tr)), "test_n": int(len(te)),
                      "strip_diagnosis": bool(strip_diagnosis),
                      "kolom_note": tr_note, "kolom_code": tr_code}}

    maj = tr["code"].mode().iat[0]
    pred_maj = pd.Series([maj] * len(te))
    out["majority_class"] = {
        "class": maj,
        "exact_norm": float((pred_maj == te["code"]).mean()),
    }

    def tfidf_report(x_tr, x_te, tag):
        model = LogisticRegression(max_iter=2000, C=5.0)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        xa = vec.fit_transform(x_tr)
        xb = vec.transform(x_te)
        model.fit(xa, tr["code"])
        p = model.predict(xb)
        mi = precision_recall_fscore_support(te["code"], p, average="micro", zero_division=0)
        ma = precision_recall_fscore_support(te["code"], p, average="macro", zero_division=0)
        out[tag] = {"exact_norm": float((p == te["code"].values).mean()),
                    "f1_micro": float(mi[2]), "f1_macro": float(ma[2]),
                    "n_features": int(xa.shape[1])}

    tfidf_report(tr[tr_note], te[te_note], "tfidf_raw")
    if strip_diagnosis:
        terms = list(terms_extra or [])
        if "diagnosis" in tr.columns:
            terms += [str(d).strip() for d in tr["diagnosis"].dropna() if str(d).strip()]
        else:
            terms += kaggle_terms()
        terms = sorted(set(t for t in terms if t), key=len, reverse=True)
        if terms:
            tr2 = tr[tr_note].map(lambda s: strip_terms(s, terms))
            te2 = te[te_note].map(lambda s: strip_terms(s, terms))
            tfidf_report(tr2, te2, "tfidf_diagnosis_stripped")
            out["stripped_terms_n"] = len(terms)
        else:
            out["stripped_terms_n"] = 0
            print("      [PERINGATAN] tidak ada istilah untuk --strip-diagnosis")
    return out


def rank_candidates(tok, model, note, candidates) -> list:
    import torch

    prompt = PROMPT_TEMPLATE.format(clinical_note=str(note))
    p_ids = tok(prompt, return_tensors="pt", truncation=True, max_length=2048).input_ids
    device = next(model.parameters()).device
    p_ids = p_ids.to(device)
    with torch.no_grad():
        loss_p = float(model(p_ids, labels=p_ids).loss)
    n_p = p_ids.shape[1]
    scored = []
    for code in candidates:
        full = tok(prompt + code, return_tensors="pt", truncation=True,
                   max_length=2048).input_ids.to(device)
        n_f = full.shape[1]
        if n_f <= n_p:
            continue
        with torch.no_grad():
            loss_f = float(model(full, labels=full).loss)
        nll = loss_f * n_f - loss_p * n_p
        scored.append((code, -nll / max(1, n_f - n_p)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [c for c, _ in scored]


def topk_run(df, model_dir, adapter_dir, n_samples, ks=(1, 3, 5)) -> dict:
    import torch
    from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)

    if not torch.cuda.is_available():
        raise RuntimeError("--topk butuh GPU (CUDA). Jalankan di env train_llm dengan GPU.")
    enable_full_gpu()
    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=False)
    if getattr(cfg, "auto_map", None):
        cfg.auto_map = {}
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    _load_kw = dict(config=cfg, quantization_config=bnb,
                    device_map="auto", trust_remote_code=False)
    _mm = max_memory()
    if _mm is not None:
        _load_kw["max_memory"] = _mm
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), **_load_kw)
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    candidates = sorted(set(df["gold_norm"]) - {""})
    sub = df.head(n_samples)
    hit = {k: 0 for k in ks}
    rr = 0.0
    t0 = time.time()
    for i, (_, r) in enumerate(sub.iterrows(), 1):
        ranked = rank_candidates(tok, model, r["note"], candidates)
        rank = ranked.index(r["gold_norm"]) + 1 if r["gold_norm"] in ranked else 0
        for k in ks:
            hit[k] += int(0 < rank <= k)
        rr += (1.0 / rank) if rank else 0.0
        if i % 10 == 0:
            print(f"      topk {i}/{len(sub)} ({time.time() - t0:.0f}s)", flush=True)
    return {"n": int(len(sub)), "candidates_n": len(candidates),
            **{f"top{k}": hit[k] / max(1, len(sub)) for k in ks},
            "mrr": rr / max(1, len(sub))}


def seed_aggregate(pattern) -> dict:
    files = sorted(glob.glob(str(BASE / pattern)))
    if not files:
        return {}
    rows = []
    for f in files:
        df = load_pred(f)
        rows.append({"file": Path(f).name, "n": len(df),
                     "exact_norm": float(df["exact_norm"].mean()),
                     "hierarchical": float(df["hierarchical"].mean() or 0.0)})
    out = {"files": rows}
    for col in ("exact_norm", "hierarchical"):
        vals = [r[col] for r in rows]
        out[col] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "min": float(np.min(vals)), "max": float(np.max(vals))}
    return out


def main():
    ap = argparse.ArgumentParser(description="Suite metrik evaluasi medical coding")
    ap.add_argument("--pred", action="append", default=[],
                    help="nama=path.csv (boleh berulang)")
    ap.add_argument("--baseline-train", default=None)
    ap.add_argument("--baseline-test", default=None)
    ap.add_argument("--strip-diagnosis", action="store_true")
    ap.add_argument("--ontology-file", default=None,
                    help="file daftar kode ICD-10-CM sah (satu per baris / kolom pertama CSV)")
    ap.add_argument("--label-space-file", default=None,
                    help="CSV/teks ruang label sah; default: kode di file prediksi (test gold)")
    ap.add_argument("--strip-terms-file", default=None,
                    help="teks: satu istilah diagnosis per baris untuk probe de-leakage baseline")
    ap.add_argument("--tokenizer", default=str(MODEL_DIR))
    ap.add_argument("--no-tokenizer", action="store_true")
    ap.add_argument("--max-len-train", type=int, default=1024)
    ap.add_argument("--max-len-infer", type=int, default=2048)
    ap.add_argument("--topk", action="store_true")
    ap.add_argument("--topk-adapter", default=None)
    ap.add_argument("--topk-model", default=str(MODEL_DIR))
    ap.add_argument("--topk-n", type=int, default=50)
    ap.add_argument("--seed-files", default=None, help="glob file prediksi multi-seed")
    ap.add_argument("--out", default="metrics_suite_report.json")
    ap.add_argument("--per-code-out", default="metrics_per_code.csv")
    a = ap.parse_args()

    report = {"config": {"pred_files": a.pred, "tokenizer": None if a.no_tokenizer else a.tokenizer,
                         "max_len_train": a.max_len_train, "max_len_infer": a.max_len_infer},
              "models": {}, "mcnemar": {}, "holm": {}, "baseline": None, "seed_runs": None}

    ontology = None
    if a.ontology_file:
        p = Path(a.ontology_file)
        assert p.exists(), f"ontology file tidak ada: {p}"
        ontology = set()
        with open(p, encoding="utf-8") as f:
            for line in f:
                for c in parse_codes(line):
                    ontology.add(compact(c))
        print(f"Ontologi: {len(ontology)} kode dari {p.name}")

    label_space = None
    if a.label_space_file:
        lp = Path(a.label_space_file)
        if not lp.is_absolute():
            lp = BASE / lp
        assert lp.exists(), f"label space tidak ada: {lp}"
        label_space = load_label_space(lp)
        print(f"Ruang label: {len(label_space)} kode dari {lp.name}")

    tokenizer = None
    if not a.no_tokenizer:
        tok_path = Path(a.tokenizer)
        if tok_path.exists():
            tokenizer = load_tokenizer(tok_path)
        else:
            print(f"[PERINGATAN] tokenizer tidak ada di {tok_path}; truncation dilewati")

    dfs = {}
    per_code_frames = []
    for spec in a.pred:
        assert "=" in spec, f"--pred harus 'nama=path': {spec}"
        name, path = spec.split("=", 1)
        p = Path(path)
        if not p.is_absolute():
            p = BASE / p
        print(f"[pred] {name}: {p.name}")
        df = load_pred(p)
        dfs[name] = df
        m = file_metrics(df, name, label_space=label_space, ontology=ontology, tokenizer=tokenizer,
                         max_len_train=a.max_len_train, max_len_infer=a.max_len_infer)
        report["models"][name] = m
        per_code_frames.append(per_code_table(df, name))
        print(f"      n={m['n']} exact_norm={m['exact_norm']:.3f} hier={m['hierarchical']:.3f} "
              f"f1_macro={m['f1_macro']:.3f} parse_fail={m['parse_failure_rate']:.3f} "
              f"valid_label={m['valid_labelset_rate']:.3f}")

    names = list(dfs)
    if len(names) >= 2:
        print("\n[McNemar + Holm]")
        pairs, pvals_exact, pvals_hier = [], [], []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                x, y = names[i], names[j]
                if len(dfs[x]) != len(dfs[y]):
                    print(f"      lewati {x} vs {y}: jumlah baris beda")
                    continue
                if not (dfs[x]["gold_norm"].values == dfs[y]["gold_norm"].values).all():
                    print(f"      lewati {x} vs {y}: gold tidak identik/urutan beda")
                    continue
                pairs.append((x, y))
                pvals_exact.append(mcnemar_test(dfs[x], dfs[y], "exact_norm")["pvalue"])
                pvals_hier.append(mcnemar_test(dfs[x], dfs[y], "hierarchical")["pvalue"])
        if pairs:
            adj_e, adj_h = holm(pvals_exact), holm(pvals_hier)
            for idx, (x, y) in enumerate(pairs):
                key = f"{x} vs {y}"
                report["mcnemar"][key] = {"exact": mcnemar_test(dfs[x], dfs[y], "exact_norm"),
                                          "hierarchical": mcnemar_test(dfs[x], dfs[y], "hierarchical")}
                report["holm"][key] = {"exact_pvalue_holm": adj_e[idx], "exact_significant_holm": adj_e[idx] < 0.05,
                                       "hierarchical_pvalue_holm": adj_h[idx],
                                       "hierarchical_significant_holm": adj_h[idx] < 0.05}
                e, h = report["mcnemar"][key]["exact"], report["mcnemar"][key]["hierarchical"]
                print(f"      {key:26s} exact p={e['pvalue']:.4f} -> Holm {adj_e[idx]:.4f} "
                      f"{'SIGNIFIKAN' if adj_e[idx] < 0.05 else '-'} | "
                      f"hier p={h['pvalue']:.3g} -> Holm {adj_h[idx]:.3g}")

    if a.baseline_train and a.baseline_test:
        print("\n[Baseline non-LLM]")
        terms_extra = None
        if a.strip_terms_file:
            tp = Path(a.strip_terms_file)
            if not tp.is_absolute():
                tp = BASE / tp
            if tp.exists():
                terms_extra = [l.strip() for l in tp.read_text(encoding="utf-8").splitlines() if l.strip()]
                print(f"      istilah strip: {len(terms_extra)} dari {tp.name}")
            else:
                print(f"      [PERINGATAN] strip-terms-file tidak ada: {tp}")
        report["baseline"] = baseline_run(a.baseline_train, a.baseline_test,
                                          a.strip_diagnosis, terms_extra)
        b = report["baseline"]
        print(f"      majority ({b['majority_class']['class']}): exact={b['majority_class']['exact_norm']:.3f}")
        for tag in ("tfidf_raw", "tfidf_diagnosis_stripped"):
            if tag in b:
                print(f"      {tag:26s} exact={b[tag]['exact_norm']:.3f} f1_macro={b[tag]['f1_macro']:.3f}")

    if a.topk:
        if not dfs:
            print("[PERINGATAN] --topk butuh --pred (dengan kolom note)")
        else:
            name = names[0]
            print(f"\n[Top-k teacher forcing] model={Path(a.topk_model).name} "
                  f"adapter={a.topk_adapter or '-'} n={a.topk_n}")
            report["topk"] = topk_run(dfs[name], Path(a.topk_model),
                                      Path(a.topk_adapter) if a.topk_adapter else None, a.topk_n)
            print(f"      {report['topk']}")

    if a.seed_files:
        print(f"\n[Multi-seed] pola: {a.seed_files}")
        report["seed_runs"] = seed_aggregate(a.seed_files)
        sr = report["seed_runs"]
        if sr.get("files"):
            for r in sr["files"]:
                print(f"      {r['file']:34s} n={r['n']:4d} exact={r['exact_norm']:.3f} hier={r['hierarchical']:.3f}")
            print(f"      exact mean={sr['exact_norm']['mean']:.3f} +/- {sr['exact_norm']['std']:.3f} | "
                  f"hier mean={sr['hierarchical']['mean']:.3f} +/- {sr['hierarchical']['std']:.3f}")

    if per_code_frames:
        combined = pd.concat(per_code_frames, ignore_index=True)
        combined.to_csv(BASE / a.per_code_out, index=False)
        print(f"\nPer-kode: {a.per_code_out} ({len(combined)} baris)")

    report["summary"] = {
        name: {k: m.get(k) for k in ("n", "exact_norm", "exact_norm_ci95", "hierarchical",
                                     "hierarchical_ci95", "f1_macro", "parse_failure_rate",
                                     "valid_syntax_rate", "valid_labelset_rate",
                                     "valid_ontology_rate", "label_space_source")}
        for name, m in report["models"].items()
    }

    (BASE / a.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Report: {a.out}")


if __name__ == "__main__":
    main()
