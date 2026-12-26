"""Bekukan test-set benchmark multi-model.

Output (folder benchmark_multi/data):
  fiscaai_top200_test.csv      case, gold (200 kode, test 15% dari pool top-200)
  medsynth_test.csv            case, gold (kategori 3 huruf, test split v2)
  nisten_test.csv              case (patient_scenario), gold (ICD-10 penuh)
  liveclin_test.csv            case (scenario), gold (3 huruf)
  fewshot_<dataset>.json       [{case, code}, ...] x5
  meta.json                    ringkasan ukuran + few-shot info
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'benchmark_multi' / 'data'
OUT.mkdir(parents=True, exist_ok=True)

CODE_LEAK_RE = re.compile(r"\b[A-Z]\d{1,3}(?:\.[A-Z0-9]{1,4}|\.)\b")
CODE_RE = re.compile(r"\b([A-Z]\d{2,3}(?:\.[A-Z0-9]{1,4})?)\b")
STOP = {
    "acute", "chronic", "unspecified", "other", "with", "without", "initial", "subsequent",
    "encounter", "sequela", "disease", "disorder", "disorders", "syndrome", "infection",
    "pain", "left", "right", "bilateral", "upper", "lower", "type", "stage", "grade",
    "history", "patient", "secondary", "primary", "benign", "malignant", "fracture",
    "injury", "poisoning", "adverse", "effect", "underdosing", "intentional", "accidental",
    "complication", "complications", "manifestation", "classified", "elsewhere", "site", "sites",
}
meta = {}


def norm(c):
    return re.sub(r'[^A-Z0-9.]', '', str(c).upper()).rstrip('.')


def clean_aplus(text, code, diag):
    t = str(text)
    t = re.sub(rf"\b{re.escape(str(code).strip().rstrip('.'))}\.?\b", "", t, flags=re.I)
    t = CODE_LEAK_RE.sub("", t)
    for tok in [x for x in re.findall(r"[a-z]{4,}", str(diag).lower()) if x not in STOP]:
        t = re.sub(rf"\b{re.escape(tok)}\b", "specific clinical", t, flags=re.I)
    t = re.sub(r"\(\s*\)", "", t)
    t = re.sub(r"(?:,\s*|\s+)(?:and|or|with|of|for|due to|including|coded as|code)\s*\.", ".", t, flags=re.I)
    t = re.sub(r"\s+([.,;:])", r"\1", t)
    t = re.sub(r"\.+", ".", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()


def truncate_words(s, n):
    w = str(s).split()
    return " ".join(w[:n]) if len(w) > n else str(s)


# ============================================================ 1. FiscaAI top-200
def build_fiscaai(top_n=200):
    t0 = time.time()
    path = ROOT / 'deleak_fiscaai_full_train.csv'
    assert path.exists(), path
    df = pd.read_csv(path, usecols=['case', 'explanation', 'codes', 'diagnosis']).dropna().reset_index(drop=True)
    df['case'] = [clean_aplus(c, cd, dg) for c, cd, dg in zip(df['case'], df['codes'], df['diagnosis'])]
    df = df[df['case'].str.len().gt(20) & df['codes'].astype(str).str.strip().ne('')]
    df = df.drop_duplicates(subset=['case', 'codes']).reset_index(drop=True)
    vc = df['codes'].value_counts()
    df = df[df['codes'].isin(vc[vc >= 2].index)].reset_index(drop=True)

    vc = df['codes'].value_counts()
    keep_codes = vc.head(top_n).index.tolist()
    df = df[df['codes'].isin(keep_codes)].reset_index(drop=True)

    # anti near-duplicate per kode
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    keep = []
    for _c, grp in df.groupby('codes', sort=False):
        idxs, texts = grp.index.tolist(), grp['case'].astype(str).tolist()
        if len(texts) <= 1:
            keep.extend(idxs)
            continue
        v = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=1).fit_transform(texts)
        sim = cosine_similarity(v)
        drop = set()
        for a in range(len(idxs)):
            if a in drop:
                continue
            keep.append(idxs[a])
            for b in range(a + 1, len(idxs)):
                if sim[a, b] >= 0.88:
                    drop.add(b)
    df = df.loc[sorted(keep)].reset_index(drop=True)
    vc = df['codes'].value_counts()
    df = df[df['codes'].isin(vc[vc >= 10].index)].reset_index(drop=True)

    from sklearn.model_selection import train_test_split
    tv, te = train_test_split(df, test_size=0.15, stratify=df['codes'], random_state=42)
    tr, va = train_test_split(tv, test_size=0.15 / 0.85, stratify=tv['codes'], random_state=43)
    tr, va, te = [x.reset_index(drop=True) for x in (tr, va, te)]

    # test dibatasi 400 baris (2 per kode, campur acak)
    te_small = (te.sample(frac=1.0, random_state=42)
                  .groupby('codes', group_keys=False)
                  .head(2)
                  .reset_index(drop=True))
    if len(te_small) > 400:
        te_small = te_small.sample(400, random_state=42).reset_index(drop=True)

    test = pd.DataFrame({'case': te_small['case'].astype(str),
                         'gold': te_small['codes'].map(norm),
                         'diagnosis': te_small['diagnosis'].astype(str)})
    test.to_csv(OUT / 'fiscaai_top200_test.csv', index=False)

    # few-shot: 5 kode berbeda dari train
    fs_codes = sorted(tr['codes'].unique())[:5]
    few = []
    for c in fs_codes:
        row = tr[tr['codes'] == c].iloc[0]
        few.append({'case': truncate_words(row['case'], 90), 'code': str(c)})
    (OUT / 'fewshot_fiscaai_top200.json').write_text(json.dumps(few, indent=2, ensure_ascii=False), encoding='utf-8')

    meta['fiscaai_top200'] = {
        'pool_rows': int(len(df)), 'train': int(len(tr)), 'val': int(len(va)),
        'test_full': int(len(te)), 'test_used': int(len(test)),
        'codes': int(df['codes'].nunique()),
        'support_min': int(df['codes'].value_counts().min()),
        'support_median': int(df['codes'].value_counts().median()),
        'fewshot_codes': [str(c) for c in fs_codes],
        'seconds': round(time.time() - t0, 1),
    }
    print(f"[fiscaai_top200] pool {len(df):,} | test {len(te):,} -> dipakai {len(test)} | "
          f"{df['codes'].nunique()} kode | {time.time()-t0:.0f}s")


# ============================================================ 2. MedSynth
def build_medsynth():
    src = ROOT / 'split_test_medsynth_v2_full.csv'
    tr_src = ROOT / 'split_train_medsynth_v2_full.csv'
    te = pd.read_csv(src)[['case', 'codes', 'diagnosis']].rename(columns={'codes': 'gold'})
    tr = pd.read_csv(tr_src)[['case', 'codes']]

    # 1 per kode, maks 300
    te1 = te.groupby('gold', group_keys=False).head(1).sample(frac=1.0, random_state=42)
    test = te1.head(300).reset_index(drop=True)
    test['gold'] = test['gold'].map(norm)
    test.to_csv(OUT / 'medsynth_test.csv', index=False)

    fs_codes = sorted(tr['codes'].unique())[:5]
    few = []
    for c in fs_codes:
        row = tr[tr['codes'] == c].iloc[0]
        few.append({'case': truncate_words(row['case'], 90), 'code': str(c)})
    (OUT / 'fewshot_medsynth.json').write_text(json.dumps(few, indent=2, ensure_ascii=False), encoding='utf-8')

    meta['medsynth'] = {'test_available': int(len(te)), 'test_used': int(len(test)),
                        'codes_test': int(test['gold'].nunique()), 'codes_total': int(tr['codes'].nunique()),
                        'fewshot_codes': [str(c) for c in fs_codes]}
    print(f"[medsynth] test {len(te):,} -> dipakai {len(test)} | {test['gold'].nunique()} kategori")


# ============================================================ 3. nisten
def build_nisten():
    p = ROOT / '_hf_cache' / 'nisten__opus5-5-doctor-patient-conversations-all-human-diseases' / \
        'opus5-5diseaseconversations.jsonl'
    assert p.exists(), p
    rows = [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
    recs = []
    for r in rows:
        raw = r.get('icd10')
        m = CODE_RE.search(str(raw).upper()) if raw else None
        case = str(r.get('patient_scenario') or '').strip()
        if m and len(case.split()) >= 30:
            recs.append({'case': case, 'gold': norm(m.group(1)),
                         'diagnosis': str(r.get('name') or '').strip()})
    df = pd.DataFrame(recs).drop_duplicates(subset=['case']).reset_index(drop=True)

    test = (df.groupby('gold', group_keys=False).head(1)
              .sample(min(300, df['gold'].nunique()), random_state=42).reset_index(drop=True))
    rest = df.drop(test.index)
    test.to_csv(OUT / 'nisten_test.csv', index=False)

    fs_codes = sorted(rest['gold'].unique())[:5]
    few = []
    for c in fs_codes:
        row = rest[rest['gold'] == c].iloc[0]
        few.append({'case': truncate_words(row['case'], 90), 'code': str(c)})
    (OUT / 'fewshot_nisten.json').write_text(json.dumps(few, indent=2, ensure_ascii=False), encoding='utf-8')

    meta['nisten'] = {'rows_raw': int(len(rows)), 'valid': int(len(df)), 'test_used': int(len(test)),
                      'codes_total': int(df['gold'].nunique()),
                      'fewshot_codes': [str(c) for c in fs_codes]}
    print(f"[nisten] valid {len(df):,} | test {len(test)} | {df['gold'].nunique()} kode")


# ============================================================ 4. LiveClin
def build_liveclin():
    p = ROOT / '_hf_cache' / 'AQ-MedAI__LiveClin' / 'data' / '2025_H1' / '2025_H1.jsonl'
    assert p.exists(), p
    rows = [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
    recs = []
    for r in rows:
        raw = str(r.get('ICD-10', '')).strip()
        m = re.match(r'^([A-Z]\d{2,3})(?:\.([A-Z0-9]{1,4}))?', raw)
        case = str((r.get('exam_creation') or {}).get('final_policy', {}).get('scenario') or '').strip()
        if m and len(case.split()) >= 30:
            # ICD-10 berisi kode + label spesifik kasus (mis. "J37 Chronic laryngitis...").
            # Level2_Detail BUKAN diagnosis: isinya daftar semua kode dalam satu blok.
            desc = raw[m.end():].lstrip(' -:').strip()
            diag = desc or str(r.get('title') or '').strip()
            recs.append({'case': case, 'gold': norm(m.group(1)), 'diagnosis': diag})
    df = pd.DataFrame(recs).drop_duplicates(subset=['case']).reset_index(drop=True)

    test = (df.groupby('gold', group_keys=False).head(1)
              .sample(min(300, df['gold'].nunique()), random_state=42).reset_index(drop=True))
    rest = df.drop(test.index)
    test.to_csv(OUT / 'liveclin_test.csv', index=False)

    fs_codes = sorted(rest['gold'].unique())[:5]
    few = []
    for c in fs_codes:
        row = rest[rest['gold'] == c].iloc[0]
        few.append({'case': truncate_words(row['case'], 90), 'code': str(c)})
    (OUT / 'fewshot_liveclin.json').write_text(json.dumps(few, indent=2, ensure_ascii=False), encoding='utf-8')

    meta['liveclin'] = {'rows_raw': int(len(rows)), 'valid': int(len(df)), 'test_used': int(len(test)),
                        'codes_total': int(df['gold'].nunique()),
                        'fewshot_codes': [str(c) for c in fs_codes]}
    print(f"[liveclin] valid {len(df):,} | test {len(test)} | {df['gold'].nunique()} kode")


if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser(description='Bekukan test-set benchmark multi-model.')
    ap.add_argument('--dataset', default='fiscaai_top200',
                    choices=['fiscaai_top200', 'all'],
                    help='Pilih dataset yang akan dibangun (default: fiscaai_top200)')
    args = ap.parse_args()

    meta_path = OUT / 'meta.json'
    if meta_path.exists():
        try:
            meta.update(json.loads(meta_path.read_text(encoding='utf-8')))
        except Exception:
            pass

    if args.dataset in ('fiscaai_top200', 'all'):
        build_fiscaai(200)
    if args.dataset == 'all':
        build_medsynth()
        build_nisten()
        build_liveclin()
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    print("\nmeta tersimpan:", meta_path)
