"""Bangun file DELEAK ukuran penuh dari pool asli FiscaAI.

Input : fiscaai_original.csv  (366.120 baris; kolom system/user/assistant/codes)
Output:
  deleak_fiscaai_full.csv        366.120 baris  (SAMA dengan pool asli)
  deleak_fiscaai_full_train.csv  pool minus 500 baris test FIXED (anti-bocor)
  deleak_fiscaai_full_test.csv   500 baris test, di-strip dengan term set penuh

Metode stripping identik dengan deleak_probe.py (hapus semua string diagnosis,
case-insensitive, longest-first), tapi memakai Aho-Corasick agar cepat.
"""
import re
import time
from pathlib import Path

import ahocorasick
import pandas as pd

BASE = Path(__file__).parent
POOL = BASE / "fiscaai_original.csv"
OUT_FULL = BASE / "deleak_fiscaai_full.csv"
OUT_TRAIN = BASE / "deleak_fiscaai_full_train.csv"
OUT_TEST = BASE / "deleak_fiscaai_full_test.csv"


def parse_diag(assistant, code):
    """Ambil diagnosis dari baris '<CODE>: <diagnosis>' di kolom assistant."""
    s = str(assistant).strip()
    m = re.search(rf"{re.escape(str(code).strip())}\s*:\s*(.+)", s, flags=re.IGNORECASE)
    return m.group(1).strip().rstrip(".") if m else ""


print("[1/5] baca pool ...", flush=True)
t0 = time.time()
pool = pd.read_csv(POOL)
print(f"      {len(pool):,} baris | {time.time()-t0:.1f}s", flush=True)

print("[2/5] ekstrak diagnosis ...", flush=True)
t0 = time.time()
pool["diagnosis"] = [parse_diag(a, c) for a, c in zip(pool["assistant"], pool["codes"])]
n_empty = int((pool["diagnosis"].astype(str).str.strip() == "").sum())
print(f"      diagnosis kosong: {n_empty} | unik: {pool['diagnosis'].nunique():,} | {time.time()-t0:.1f}s",
      flush=True)
assert n_empty == 0, "ada diagnosis yang gagal diparse"

print("[3/5] siapkan automaton strip ...", flush=True)
terms = sorted({str(d).lower().strip() for d in pool["diagnosis"] if str(d).strip()},
               key=len, reverse=True)
A = ahocorasick.Automaton()
for t in terms:
    A.add_word(t, t)
A.make_automaton()
print(f"      {len(terms):,} istilah diagnosis", flush=True)


def strip_ac(text):
    """Hapus semua istilah diagnosis (case-insensitive, longest-first)."""
    s = str(text)
    low = s.lower()
    hits = []
    for end, term in A.iter(low):
        hits.append((end - len(term) + 1, len(term)))
    if not hits:
        return re.sub(r"\s+", " ", s).strip()
    hits.sort(key=lambda x: (x[0], -x[1]))
    out, last = [], 0
    for start, ln in hits:
        if start < last:
            continue
        out.append(s[last:start])
        out.append(" ")
        last = start + ln
    out.append(s[last:])
    return re.sub(r"\s+", " ", "".join(out)).strip()


print("[4/5] strip seluruh pool ...", flush=True)
t0 = time.time()
pool["case_stripped"] = [strip_ac(x) for x in pool["user"]]
print(f"      selesai {time.time()-t0:.1f}s", flush=True)

out = pd.DataFrame({
    "case": pool["case_stripped"].astype(str),
    "explanation": pool["assistant"].astype(str),
    "codes": pool["codes"].astype(str).str.strip(),
    "diagnosis": pool["diagnosis"].astype(str),
    "case_stripped": pool["case_stripped"].astype(str),
    "case_raw": pool["user"].astype(str),
})

print("[5/5] tulis file ...", flush=True)
out.to_csv(OUT_FULL, index=False)
print(f"      {OUT_FULL.name}: {len(out):,} baris", flush=True)

# --- test FIXED: 500 baris (pakai fiscaai_test.csv bila ada, kalau tidak sample deterministik) ---
fixed_test_path = BASE / "fiscaai_test.csv"
if fixed_test_path.exists():
    fixed_test = pd.read_csv(fixed_test_path)
    test_raw = set(fixed_test["case"].astype(str))
    mask_test = out["case_raw"].isin(test_raw)
    full_test = out[mask_test].copy()
    full_train = out[~mask_test].copy()

    # jaga urutan test tetap sama dengan test FIXED
    order = {c: i for i, c in enumerate(fixed_test["case"].astype(str))}
    full_test["__ord"] = full_test["case_raw"].map(order)
    full_test = (full_test.sort_values("__ord").drop(columns="__ord")
                 .drop_duplicates(subset=["case_raw"], keep="first").reset_index(drop=True))
else:
    print("      [info] fiscaai_test.csv tidak ada -> sampling 500 baris unik (random_state=42)", flush=True)
    uniq = out.drop_duplicates(subset=["case_raw"], keep="first")
    full_test = uniq.sample(n=min(500, len(uniq)), random_state=42).reset_index(drop=True)
    test_raw = set(full_test["case_raw"].astype(str))
    full_train = out[~out["case_raw"].isin(test_raw)].reset_index(drop=True)

full_train.to_csv(OUT_TRAIN, index=False)
full_test.to_csv(OUT_TEST, index=False)
legacy_test_out = BASE / "deleak_fiscaai_test.csv"
if not legacy_test_out.exists():
    full_test.to_csv(legacy_test_out, index=False)
    print(f"      {legacy_test_out.name}: {len(full_test):,} baris (kompatibilitas notebook)", flush=True)
print(f"      {OUT_TRAIN.name}: {len(full_train):,} baris", flush=True)
print(f"      {OUT_TEST.name}: {len(full_test):,} baris (unik dari 500 test)", flush=True)

# --- ringkasan & validasi ---
print("\n== VALIDASI ==")
print("baris file full == baris pool:", len(out) == len(pool), f"({len(out):,} vs {len(pool):,})")
print("kode unik:", out["codes"].nunique(), "| sebelum (10k): 4.311 | pool:", pool["codes"].nunique())
print("duplikat baris penuh:", int(out.duplicated().sum()), "| duplikat case_raw:", int(out.duplicated(subset=["case_raw"]).sum()))
changed = (out["case"] != out["case_raw"]).mean()
removed = ((out["case_raw"].str.len() - out["case"].str.len()) / out["case_raw"].str.len().clip(lower=1)).mean()
print(f"case berubah: {changed:.1%} | rata-rata karakter terbuang: {removed:.1%}")

resid = [d.lower() in c.lower()
         for d, c in zip(out["diagnosis"], out["case"])
         if len(str(d)) > 5]
print(f"residu diagnosis di case stripped: {sum(resid):,}/{len(resid):,} ({sum(resid)/len(resid):.3%})")
code_resid = sum(str(c).strip().rstrip(".").lower() in s.lower()
                 for c, s in zip(out["codes"], out["case"]))
print(f"residu kode di case stripped: {code_resid:,}/{len(out):,}")

print("\ncontoh:")
for i in (0, 1):
    print(" RAW :", out["case_raw"].iloc[i][:180])
    print(" DIAG:", out["diagnosis"].iloc[i])
    print(" STR :", out["case"].iloc[i][:180])
    print()
