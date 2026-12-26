"""Download dataset asli FiscaAI/synth-ehr-icd10cm-prompt -> fiscaai_original.csv
(murni apa adanya: system, user, assistant, codes)."""
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
except Exception:
    pass

BASE = Path(__file__).parent

from datasets import load_dataset

print("mengunduh FiscaAI/synth-ehr-icd10cm-prompt ...", flush=True)
ds = load_dataset("FiscaAI/synth-ehr-icd10cm-prompt")
print(ds, flush=True)
split = "train" if "train" in ds else list(ds.keys())[0]
df = ds[split].to_pandas()
print("kolom:", df.columns.tolist(), "baris:", len(df), flush=True)


def flat(v):
    if isinstance(v, (list, tuple)):
        return ";".join(str(x) for x in v)
    return v


df["codes"] = df["codes"].map(flat)
out = BASE / "fiscaai_original.csv"
df.to_csv(out, index=False)
print(f"tersimpan: {out} ({out.stat().st_size/1e6:.0f} MB)", flush=True)
print(df.head(2).to_string(max_cols=4), flush=True)
