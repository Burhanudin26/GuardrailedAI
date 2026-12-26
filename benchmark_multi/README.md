# Benchmark Multi-Model — FiscaAI Top-200 (Zero-shot, Few-shot & Taxonomy-Only RAG)

Folder ini berisi skrip dan notebook benchmark pada dataset beku **FiscaAI Top-200** (400 kasus, 200 kode ICD-10-CM penuh) untuk membandingkan **Phi-4-mini FT Top-1.000** dengan model LLM umum & biomedis pada tiga kondisi: **zero-shot**, **few-shot (k=5)**, dan **RAG taksonomi (dense, top-k=10)**.

Semua notebook menggunakan library bersama **`benchlib.py`** (prompt, kuantisasi 4-bit NF4 + bf16, decoding greedy, VRAM guard, metrik lengkap, tabel per-kode, dan timing 3 tugas).

## Notebook yang Tersedia

| Model | Zero-shot & Few-shot | RAG (Taxonomy-Only) |
|---|---|---|
| **Phi-4-mini (FT FiscaAI Top-1000)** | `bench_phi4_ft__fiscaai_top200.ipynb` | — |
| **Phi-4-mini (base)** | `bench_phi4_base__fiscaai_top200.ipynb` | `bench_phi4_base__fiscaai_top200__rag.ipynb` |
| **Qwen2.5-7B-Instruct** | `bench_qwen25_7b__fiscaai_top200.ipynb` | `bench_qwen25_7b__fiscaai_top200__rag.ipynb` |
| **Llama-3.1-8B-Instruct** | `bench_llama31_8b__fiscaai_top200.ipynb` | `bench_llama31_8b__fiscaai_top200__rag.ipynb` |
| **Mistral-7B-Instruct-v0.3** | `bench_mistral_7b__fiscaai_top200.ipynb` | `bench_mistral_7b__fiscaai_top200__rag.ipynb` |
| **OpenBioLLM-Llama3-8B** | `bench_openbiollm_8b__fiscaai_top200.ipynb` | `bench_openbiollm_8b__fiscaai_top200__rag.ipynb` |
| **MedGemma-4B-IT** *(gated)* | — | `bench_medgemma_4b__fiscaai_top200__rag.ipynb` |
| **Meditron3-8B** *(gated)* | — | `bench_meditron3_8b__fiscaai_top200__rag.ipynb` |

## RAG Taksonomi (Mode `rag`)

- **Indeks**: `data/icd10cm_top1000.csv` — 1.000 kode + deskripsi kanonik (**tanpa narasi klinis `case`/`explanation` dari train/val**).
- **Retriever default**: `dense` (`BAAI/bge-base-en-v1.5`, CPU) — tidak memakai VRAM GPU. Alternatif: `bm25` (`rank_bm25`).
  Override model embedding dengan environment variable `RAG_DENSE_MODEL`.
- **top_k**: `10` (greedy, `max_new_tokens=32`).
- **Batas recall teoretis**: 98% (4 kode gold: `D65`, `J40`, `L52`, `R21`; 8 baris berada di luar label space Top-1.000).

## Menyiapkan Data & Model

1. Pastikan dependensi terpasang (lihat `../requirements.txt` atau `requirements-rag.txt`).
2. Pastikan dataset de-leaked (`../deleak_fiscaai_full_train.csv`) sudah dibuat dari `download_fiscaai_original.py` dan `build_deleak_full.py`.
3. Bangun test-set beku FiscaAI Top-200:
   ```bash
   python benchmark_multi/build_data_bench.py
   ```
4. Unduh model yang diperlukan:
   ```bash
   python benchmark_multi/download_models.py --models qwen mistral openbiollm llama phi4
   ```
   *(Untuk model gated `llama`, `medgemma`, `meditron3`, login HF dan setujui lisensi repo terlebih dahulu.)*
5. Cek kesiapan:
   ```bash
   python benchmark_multi/check_models.py
   ```

## Menjalankan

- **Via Notebook**: buka salah satu file `bench_*.ipynb` lalu **Run All**.
- **Via CLI (RAG)**:
  ```bash
  python benchmark_multi/run_rag.py --models llama31_8b mistral_7b openbiollm_8b qwen25_7b phi4_base --rag-k 10 --retriever dense
  ```
- **Via CLI (single model/mode)**:
  ```bash
  python benchmark_multi/benchlib.py --model mistral_7b --dataset fiscaai_top200 --modes rag --retriever dense --rag-k 10 --force
  ```
- **Verifikasi output RAG & uji McNemar**:
  ```bash
  python benchmark_multi/verify_rag.py --models llama31_8b mistral_7b openbiollm_8b qwen25_7b phi4_base
  ```

## Hasil Bersih (`results/`)

| Model | Zero-shot exact | Few-shot exact | RAG exact | Δ RAG−zero | Recall@10 | Retrieval p50 | Generation p50 | Total p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phi-4-mini FT top-1000 | **92,25%** | 72,75% | — | — | — | — | — | — |
| Qwen2.5-7B-Instruct | 10,25% | 14,00% | **53,25%** | +43,0 pp | 76,8% | 43,9 ms | 175,2 ms | 219,9 ms |
| Llama-3.1-8B-Instruct | 3,00% | 9,50% | **49,50%** | +46,5 pp | 76,8% | 43,5 ms | 188,4 ms | 232,8 ms |
| Mistral-7B-Instruct-v0.3 | 0,75% | 10,00% | **40,50%** | +39,8 pp | 76,8% | 44,3 ms | 263,7 ms | 311,3 ms |
| Phi-4-mini base | 6,75% | 5,25% | **33,75%** | +27,0 pp | 76,8% | 43,7 ms | 106,2 ms | 154,2 ms |
| OpenBioLLM-Llama3-8B | 0,25% | 0,00% | **2,50%** | +2,3 pp | 76,8% | 44,7 ms | 249,8 ms | 297,0 ms |

### Uji McNemar (RAG vs Zero-shot)

| Model | b | c | p-value |
|---|---:|---:|---:|
| Llama-3.1-8B-Instruct | 3 | 189 | 1,17×10⁻⁴⁰ |
| Mistral-7B-Instruct-v0.3 | 0 | 159 | 5,10×10⁻³⁶ |
| Qwen2.5-7B-Instruct | 10 | 182 | 5,46×10⁻³⁵ |
| Phi-4-mini base | 8 | 116 | 7,33×10⁻²² |
| OpenBioLLM-Llama3-8B | 0 | 9 | 0,00766 |

## Output di `results/`

- `<model>__fiscaai_top200__<mode>.csv` — prediksi per baris (`case, gold, pred, raw, latency_ms` + diagnostik retrieval untuk mode `rag`).
- `per_code_<model>__fiscaai_top200__<mode>.csv` — metrik precision/recall/F1 per kode.
- `timing_<model>__fiscaai_top200.json` — waktu generasi 3 tugas (32 baris, `max_new_tokens=64`).
- `mcnemar_<model>__fiscaai_top200__rag_vs_zeroshot.json` — statistik uji McNemar.
- `summary.json` — ringkasan terpadu seluruh run.
