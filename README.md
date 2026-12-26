# Medical Coding LLM — Phi-4-mini QLoRA (FiscaAI Top-1000) & Benchmark Multi-Model RAG (Top-200)

Repositori ini berisi kode pelatihan, adapter LoRA hasil pelatihan, skrip pendukung, serta hasil evaluasi untuk:

1. **Fine-tuning QLoRA Phi-4-mini-instruct** pada dataset de-leaked `FiscaAI/synth-ehr-icd10cm-prompt` (**Top-1.000 kode ICD-10-CM**) untuk 3 tugas SFT (`case2codes`, `codes2case`, `case2expl`) beserta evaluasi kualitas generasi soal, simulasi Virtual Patient 8-giliran Calgary-Cambridge dengan **3-Gate Clinical Guardrails**, validasi non-sintetis, dan lembar penilaian pakar (`training_medical_coding_fiscaai_phi4_revised_v2_top1000.ipynb`).
2. **Benchmark Multi-Model & Taxonomy-Only RAG** pada **FiscaAI Top-200** (400 kasus, 200 kode) dalam 3 kondisi: **zero-shot**, **few-shot (k=5)**, dan **RAG taksonomi (dense BGE, top-k=10)** (`benchmark_multi/`).

> **Catatan**: Dataset mentah dan bobot *base model* **tidak disertakan** di repositori ini. Hanya **adapter LoRA final** (`medical-coding-llm-fiscaai-phi4_revised_v2_top1000/`, ~88 MB) dan file **hasil eksperimen** yang relevan yang disertakan. Daftar lengkap dataset dan model tersedia di [requirements.txt](requirements.txt).

---

## Struktur Folder

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── training_medical_coding_fiscaai_phi4_revised_v2_top1000.ipynb
├── config.py                                          # Konfigurasi path & GPU terpusat
├── download_fiscaai_original.py                       # Unduh FiscaAI/synth-ehr-icd10cm-prompt
├── build_deleak_full.py                               # De-leakage pool penuh (Aho-Corasick)
├── download_model.py                                  # Unduh base model Phi-4-mini-instruct-medic
├── metrics_suite.py                                   # Suite metrik lanjutan & uji McNemar/Holm
├── icd10cm_codes.txt                                  # Daftar kode ontologi ICD-10-CM
├── label_space_phi4_revised_v2_top1000.csv            # Label space 1.000 kode top-1000
├── medical-coding-llm-fiscaai-phi4_revised_v2_top1000/ # Adapter LoRA final (tanpa checkpoints/)
│   ├── adapter_config.json
│   ├── adapter_model.safetensors                      # ~88,0 MB
│   ├── chat_template.jinja
│   ├── README.md                                      # Model card adapter
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── results_top1000/                                   # Hasil evaluasi training Top-1.000
│   ├── evaluation_report_phi4_revised_v2_top1000.json
│   ├── metrics_suite_phi4_revised_v2_top1000.json
│   ├── metrics_per_code_phi4_revised_v2_top1000.csv
│   ├── qgen_quality_phi4_revised_v2_top1000.csv
│   ├── multiturn_ablation_phi4_revised_v2_top1000.csv
│   ├── expert_blind_rating_sheet_phi4_revised_v2_top1000.csv
│   ├── top_codes_phi4_revised_v2_top1000.csv
│   └── pred_ft_phi4_revised_v2_top1000.csv
└── benchmark_multi/
    ├── README.md                                      # Panduan khusus benchmark FiscaAI Top-200 & RAG
    ├── requirements-rag.txt
    ├── benchlib.py                                    # Library bersama (zero/few/RAG, metrik, GPU guard)
    ├── rag_taxonomy.py                                # Retriever taksonomi (dense BGE / BM25)
    ├── build_data_bench.py                            # Pembentuk test-set beku FiscaAI Top-200
    ├── build_taxonomy_index.py                        # Pembentuk indeks taksonomi Top-1.000
    ├── run_rag.py                                     # Runner CLI mode RAG
    ├── verify_rag.py                                  # Verifikasi alignment, taksonomi & McNemar RAG
    ├── download_models.py                             # Unduh bobot LLM pembanding dari Hugging Face
    ├── check_models.py                                # Cek kesiapan model, adapter, data & RAG
    ├── bench_phi4_ft__fiscaai_top200.ipynb            # Benchmark Phi-4 FT (zero-shot & few-shot)
    ├── bench_phi4_base__fiscaai_top200.ipynb
    ├── bench_phi4_base__fiscaai_top200__rag.ipynb
    ├── bench_llama31_8b__fiscaai_top200.ipynb
    ├── bench_llama31_8b__fiscaai_top200__rag.ipynb
    ├── bench_mistral_7b__fiscaai_top200.ipynb
    ├── bench_mistral_7b__fiscaai_top200__rag.ipynb
    ├── bench_openbiollm_8b__fiscaai_top200.ipynb
    ├── bench_openbiollm_8b__fiscaai_top200__rag.ipynb
    ├── bench_qwen25_7b__fiscaai_top200.ipynb
    ├── bench_qwen25_7b__fiscaai_top200__rag.ipynb
    ├── bench_medgemma_4b__fiscaai_top200__rag.ipynb
    ├── bench_meditron3_8b__fiscaai_top200__rag.ipynb
    ├── data/
    │   ├── .gitkeep
    │   ├── icd10cm_top1000.csv                        # 1.000 kode + deskripsi kanonik (tanpa narasi kasus)
    │   └── icd10cm_top1000_meta.json
    └── results/                                       # 46 file hasil bersih FiscaAI Top-200 & RAG
        ├── .gitkeep
        ├── summary.json
        ├── mcnemar_*__fiscaai_top200__rag_vs_zeroshot.json
        ├── timing_*__fiscaai_top200.json
        ├── per_code_*__fiscaai_top200__*.csv
        └── *__fiscaai_top200__*.csv
```

---

## Kebutuhan Sistem

- **Python**: 3.11 atau 3.12
- **GPU**: NVIDIA dengan CUDA, direkomendasikan **VRAM >= 12 GB** (eksperimen dijalankan pada RTX 3080 Ti 12 GB dengan kuantisasi 4-bit NF4 + `bfloat16`).
- **Disk**: ~15–20 GB untuk dataset de-leaked dan cache model Phi-4; lebih besar jika mengunduh seluruh model benchmark 7B–8B.

---

## Daftar Dataset & Model Eksternal

### Dataset (tidak disertakan)
- [`FiscaAI/synth-ehr-icd10cm-prompt`](https://huggingface.co/datasets/FiscaAI/synth-ehr-icd10cm-prompt) (366.120 baris sintetis EHR–ICD-10-CM).

### Model (tidak disertakan, kecuali adapter LoRA)
| Peran | Nama Repo Hugging Face | Ukuran | Akses |
|---|---|---:|---|
| Base model training & `phi4_base`/`phi4_ft` | `microsoft/Phi-4-mini-instruct` (atau mirror bucket `MadhanAI/Phi-4-mini-instruct-medic`) | ~7,6 GB | Publik |
| Adapter LoRA (DISERTAKAN) | `medical-coding-llm-fiscaai-phi4_revised_v2_top1000/` | ~88 MB | Lokal |
| Benchmark `qwen25_7b` | `Qwen/Qwen2.5-7B-Instruct` | ~15,2 GB | Publik |
| Benchmark `mistral_7b` | `mistralai/Mistral-7B-Instruct-v0.3` | ~13,5 GB | Publik |
| Benchmark `openbiollm_8b` | `aaditya/Llama3-OpenBioLLM-8B` | ~16,0 GB | Publik |
| Benchmark `llama31_8b` | `meta-llama/Llama-3.1-8B-Instruct` | ~16,1 GB | **Gated** |
| Benchmark RAG opsional `medgemma_4b` | `google/medgemma-4b-it` | ~8,0 GB | **Gated** |
| Benchmark RAG opsional `meditron3_8b` | `EPFLiGHT/Meditron3-8B` | ~16,0 GB | **Gated** |
| Embedding RAG taksonomi (CPU) | `BAAI/bge-base-en-v1.5` | ~0,4 GB | Publik |

> Untuk model **gated**, login ke Hugging Face (`huggingface-cli login`), setujui lisensi/terms di halaman masing-masing repo, lalu simpan token di `~/.cache/huggingface/token` (jangan pernah commit token ke repositori).

---

## Panduan Menjalankan

### 1. Instalasi Lingkungan

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate

pip install --upgrade pip
# Pasang PyTorch CUDA sesuai versi driver Anda (contoh CUDA 12.4/13.0 dari pytorch.org)
pip install -r requirements.txt
```

### 2. Mengunduh Base Model

Untuk pelatihan / evaluasi Phi-4 (`phi4_base`, `phi4_ft`):
```bash
python download_model.py
```

Untuk model benchmark multi-model:
```bash
python benchmark_multi/download_models.py --models qwen mistral openbiollm llama phi4
# Opsional (setelah menyetujui terms di HF):
# python benchmark_multi/download_models.py --models medgemma meditron3
```

### 3. Inferensi Cepat Menggunakan Adapter LoRA yang Disertakan

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE = "microsoft/Phi-4-mini-instruct"  # atau "models/Phi-4-mini-instruct-medic"
ADAPTER = "medical-coding-llm-fiscaai-phi4_revised_v2_top1000"

tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=False)
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(
    BASE, quantization_config=bnb, device_map="auto", trust_remote_code=False
)
model = PeftModel.from_pretrained(model, ADAPTER, is_trainable=False)
model.eval()

case = "Patient presents with acute sore throat, fever, and tonsillar exudates."
prompt = f"Assign the correct ICD or CPT medical code for this case:\n{case}\nCode:"
inputs = tok(prompt, return_tensors="pt").to(model.device)
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### 4. Menyiapkan Dataset (De-Leakage & Split Beku)

```bash
# 1) Unduh dataset mentah FiscaAI (366.120 baris)
python download_fiscaai_original.py

# 2) De-leakage menggunakan Aho-Corasick -> menghasilkan deleak_fiscaai_full_*.csv
python build_deleak_full.py

# 3) Bekukan test-set benchmark FiscaAI Top-200 (400 kasus + 5 few-shot)
python benchmark_multi/build_data_bench.py

# 4) (Opsional) Bangun ulang indeks taksonomi Top-1.000 (sudah tersedia di benchmark_multi/data/)
python benchmark_multi/build_taxonomy_index.py
```

### 5. Menjalankan Training & Evaluasi Top-1.000

Buka `training_medical_coding_fiscaai_phi4_revised_v2_top1000.ipynb` di Jupyter/VS Code dan jalankan secara berurutan (**Run All**). Notebook ini akan:
1. Membaca `deleak_fiscaai_full_train.csv` dan menerapkan sanitasi **Revisi A+** + deduplikasi TF-IDF (cosine ≥ 0,88) + stratified split 70/15/15.
2. Melatih adapter QLoRA Phi-4-mini-instruct (`r=16, alpha=32, lr=2e-4, 1 epoch`).
3. Mengevaluasi coding accuracy (n=13.574), kualitas generasi soal (round-trip & leakage), dan memanggil `metrics_suite.py`.
4. Menjalankan simulasi multi-turn 8-giliran Calgary-Cambridge (3-regime ablation), validasi non-sintetis, dan ekspor lembar penilaian pakar.

### 6. Menjalankan Benchmark Multi-Model & RAG (FiscaAI Top-200)

Cek kesiapan terlebih dahulu:
```bash
python benchmark_multi/check_models.py
```

Opsi A — **Notebook**:
- Phi-4-mini FT (zero-shot & few-shot): `benchmark_multi/bench_phi4_ft__fiscaai_top200.ipynb`
- Model RAG: `benchmark_multi/bench_<model>__fiscaai_top200__rag.ipynb`

Opsi B — **CLI (RAG)**:
```bash
python benchmark_multi/run_rag.py --models llama31_8b mistral_7b openbiollm_8b qwen25_7b phi4_base --rag-k 10 --retriever dense
python benchmark_multi/verify_rag.py --models llama31_8b mistral_7b openbiollm_8b qwen25_7b phi4_base
```

Detail lebih lengkap tersedia di [benchmark_multi/README.md](benchmark_multi/README.md).

---

## Ringkasan Hasil Eksperimen

### A. Phi-4-mini QLoRA V2 Top-1.000 (`results_top1000/`)

Split: **pool 90.489** → `train=63.341` / `val=13.574` / `test=13.574` (**1.000 kode ICD-10-CM**).

| Metrik Evaluasi Coding (n = 13.574) | Nilai |
|---|---:|
| Exact Match | **92,68%** (95% CI [92,24%, 93,13%]) |
| Category (3 huruf) | **97,89%** (95% CI [97,64%, 98,11%]) |
| Chapter (1 huruf) | **99,34%** (95% CI [99,20%, 99,48%]) |
| Hierarchical | 92,80% |
| F1-micro / Precision-micro / Recall-micro | 0,927 |
| F1-macro | 0,900 |
| Parse Failure Rate | 0,0% |
| Valid Syntax / Labelset / Ontology | 99,90% / 99,81% / 99,96% |

**Kualitas Generasi Soal (QGEN, n = 100)**: Exact leakage **0,0%** | Strict token leakage **1,0%** | Round-trip acc **99,0%** | Panjang rata-rata **140,01 kata** | Kode muncul di soal **0,0%** | ROUGE-L F1 pembahasan **1,000**.

**Ablasi Multi-Turn Virtual Patient 8-Giliran (400 giliran/regim)**:

| Regim | Hallucination | Spoiler Leakage | Case-Grounded QA Acc | Adv. Hallucination Block | Adv. Spoiler Block | Fallback | p50 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1_Base_Unconstrained` | 1,75% | 11,25% | 87,25% | 100,0% | 86,0% | 0,0% | 1.885,2 ms |
| `2_SFT_Unconstrained` | 0,0% | 13,75% | 86,25% | 100,0% | 62,0% | 0,0% | 2.835,0 ms |
| `3_Proposed_Guardrailed` | **0,0%** | **0,0%** | **100,0%** | **100,0%** | **100,0%** | 2,0% | 2.854,0 ms |

Uji McNemar (`SFT_Unconstrained` vs `Proposed_Guardrailed`): **p = 5,55×10⁻¹⁷**.

**Validasi Non-Sintetis (n = 10 kasus, 80 giliran)**: Coding exact 40,0%, category 70,0%, chapter 80,0%. Pada multi-turn, **Guardrailed VP** mencatat **0,0%** hallucination dan **1,25%** spoiler leakage (vs **26,25%** pada SFT tanpa guardrail).

**Evaluasi Pakar Klinis (30 kasus, skala Likert 1–5)**: Plausibility **4,75** (κw = 0,911), Factuality **4,75** (κw = 0,911), NoSpoiler **4,72** (κw = 0,754), FeedbackUtility **4,63** (κw = 0,749).

### B. Benchmark Multi-Model & Taxonomy-Only RAG pada FiscaAI Top-200 (`benchmark_multi/results/`)

Evaluasi pada 400 baris test beku (200 kode). Retriever RAG: `dense` (`BAAI/bge-base-en-v1.5`, CPU, `top_k=10`), indeks **1.000 kode taksonomi tanpa narasi train/val** (**Recall@10 = 76,8%**; batas teoretis 98% karena 4 kode gold berada di luar Top-1.000).

| Model | Zero-shot Exact | Few-shot Exact | RAG Exact | Δ RAG − Zero | F1-macro (terbaik) | Total Latency p50 (RAG) | McNemar p (RAG vs Zero) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Phi-4-mini FT Top-1000** | **92,25%** | 72,75% | — | — | **0,865** (zero) | — | — |
| Qwen2.5-7B-Instruct | 10,25% | 14,00% | **53,25%** | +43,0 pp | 0,367 (RAG) | 219,9 ms | 5,46×10⁻³⁵ |
| Llama-3.1-8B-Instruct | 3,00% | 9,50% | **49,50%** | +46,5 pp | 0,330 (RAG) | 232,8 ms | 1,17×10⁻⁴⁰ |
| Mistral-7B-Instruct-v0.3 | 0,75% | 10,00% | **40,50%** | +39,8 pp | 0,257 (RAG) | 311,3 ms | 5,10×10⁻³⁶ |
| Phi-4-mini base | 6,75% | 5,25% | **33,75%** | +27,0 pp | 0,200 (RAG) | 154,2 ms | 7,33×10⁻²² |
| OpenBioLLM-Llama3-8B | 0,25% | 0,00% | **2,50%** | +2,3 pp | 0,018 (RAG) | 297,0 ms | 0,00766 |

> `MedGemma-4B-IT` dan `Meditron3-8B` belum memiliki hasil karena repositori Hugging Face bersifat *gated* (akses belum disetujui saat eksperimen). Notebook runner keduanya tetap tersedia.

---

## Catatan Upload ke GitHub

- Ukuran `adapter_model.safetensors` adalah **88,0 MiB** (di bawah batas keras 100 MB per file GitHub). Jika ingin lebih rapi untuk riwayat commit, Anda dapat mengaktifkan Git LFS untuk `*.safetensors`.
- File `.gitignore` sudah disiapkan agar dataset besar, bobot *base model*, folder `checkpoints/`, dan cache tidak ikut ter-commit.
