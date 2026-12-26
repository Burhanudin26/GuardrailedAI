"""Bangun indeks taksonomi Top-1000 (kode + deskripsi kanonik) untuk RAG.

Hanya kolom label `codes` dan `diagnosis` yang dipakai. Tidak ada narasi klinis
(`case`) dari train/val yang masuk ke indeks.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'benchmark_multi' / 'data' / 'icd10cm_top1000.csv'
META = ROOT / 'benchmark_multi' / 'data' / 'icd10cm_top1000_meta.json'

labels = pd.read_csv(ROOT / 'label_space_phi4_revised_v2_top1000.csv')['codes'].astype(str).str.strip()
train = pd.read_csv(ROOT / 'deleak_fiscaai_full_train.csv', usecols=['codes', 'diagnosis'])
train['codes'] = train['codes'].astype(str).str.strip()
train['diagnosis'] = train['diagnosis'].astype(str).str.strip()

# satu deskripsi kanonik per kode
g = train.groupby('codes')['diagnosis'].agg(lambda x: x.mode().iloc[0] if len(x.mode()) else x.iloc[0])
missing = [c for c in labels if c not in g.index]
dup = labels[labels.duplicated()].tolist()
out = pd.DataFrame({
    'code': labels.tolist(),
    'description': [g.get(c, '') for c in labels],
})
out = out.drop_duplicates('code').reset_index(drop=True)
empty = out[out['description'].str.len() == 0]['code'].tolist()

assert not missing, f'kode tanpa deskripsi: {missing[:10]}'
assert not dup, f'duplikat: {dup[:10]}'
assert not empty, f'deskripsi kosong: {empty[:10]}'
assert len(out) == 1000
out.to_csv(OUT, index=False)

test = pd.read_csv(ROOT / 'benchmark_multi' / 'data' / 'fiscaai_top200_test.csv')
gold = set(test['gold'].astype(str))
outside = sorted(gold - set(out['code']))
meta = {
    'rows': int(len(out)),
    'source_codes': 'label_space_phi4_revised_v2_top1000.csv',
    'source_descriptions': 'deleak_fiscaai_full_train.csv (kolom diagnosis, bukan case)',
    'narratives_indexed': 0,
    'test_codes': len(gold),
    'test_codes_outside_yk': outside,
    'test_rows_outside_yk': int(test['gold'].astype(str).isin(outside).sum()),
}
META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
print('taxonomy:', OUT, '| rows', len(out))
print('deskripsi kosong:', len(empty), '| kode test di luar Y_K:', outside,
      '| baris test di luar Y_K:', meta['test_rows_outside_yk'])
print(out.head(5).to_string(index=False))
