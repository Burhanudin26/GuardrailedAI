"""Konfigurasi terpusat proyek Medical Coding LLM (portabel).

Semua skrip dan notebook membaca path dan setting dari file ini.
Cukup sesuaikan nilai di sini bila diperlukan.

Verifikasi cepat:  python config.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# ------------------------------------------------------------------ path proyek
PROJECT_DIR = Path(__file__).resolve().parent
APP_DIR = PROJECT_DIR / "MedicalCodingApp"
MODELS_DIR = PROJECT_DIR / "models"

# ------------------------------------------------------------------ model & adapter
# Base model Phi-4-mini-instruct (unduh via download_model.py) dan adapter LoRA.
MODEL_DIR = MODELS_DIR / "Phi-4-mini-instruct-medic"
ADAPTERS = {
    "fiscaai_top1000": PROJECT_DIR / "medical-coding-llm-fiscaai-phi4_revised_v2_top1000",
}
DEFAULT_ADAPTER = ADAPTERS["fiscaai_top1000"]
MERGED_DIR = MODELS_DIR / "finetuned"                     # hasil merge fp16

# ------------------------------------------------------------------ data
DATA = {
    "kaggle_train": PROJECT_DIR / "data_kaggle_train.csv",
    "kaggle_test": PROJECT_DIR / "data_kaggle_test.csv",
    "app_train": APP_DIR / "data_kaggle_train.csv",
    "fiscaai_train": PROJECT_DIR / "fiscaai_train.csv",
    "fiscaai_test": PROJECT_DIR / "fiscaai_test.csv",
    "multitask_train": PROJECT_DIR / "data_multitask_train.jsonl",
    "multitask_val": PROJECT_DIR / "data_multitask_val.jsonl",
    "multitask_test": PROJECT_DIR / "data_multitask_test.jsonl",
}

# ------------------------------------------------------------------ dataset Kaggle
KAGGLE_DATASET = "sergionefedov/patient-records-100k-patients-15-conditions"
KAGGLE_VERSION = "3"


def resolve_kaggle_cache(download: bool = False) -> Path:
    """Cari folder cache dataset Kaggle di PC ini.

    Urutan pencarian: env `KAGGLE_CACHE` -> standar kagglehub (~/.cache) versi
    yang dipakai -> folder dataset. Bila tidak ada dan `download=True`, unduh
    lewat kagglehub.
    """
    candidates = []
    env = os.environ.get("KAGGLE_CACHE")
    if env:
        candidates.append(Path(env))
    base = Path.home() / ".cache" / "kagglehub" / "datasets" / KAGGLE_DATASET
    candidates += [base / "versions" / KAGGLE_VERSION, base]
    for c in candidates:
        if (c / "diagnoses.csv").exists() and (c / "patients.csv").exists():
            return c
    if download:
        import kagglehub  # import lambat: hanya saat benar-benar perlu unduh
        return Path(kagglehub.dataset_download(KAGGLE_DATASET))
    return candidates[0]


# Cache dataset Kaggle yang dipakai prepare_kaggle/build_multitask_data/
# recalibrate_eval/benchmark/audit/metrics_suite.
KAGGLE_CACHE = resolve_kaggle_cache()

# ------------------------------------------------------------------ konfigurasi runtime lokal
CONDA_ENV = os.environ.get("CONDA_DEFAULT_ENV", "default")
CONDA_ROOT = Path(sys.prefix)
CONDA_PYTHON = Path(sys.executable)

# Referensi GPU saat eksperimen utama dijalankan.
GPU_NAME = "NVIDIA GeForce RTX 3080 Ti (referensi)"
GPU_VRAM_GB = 12.0
TORCH_REQUIRED = "torch>=2.2.0 (CUDA)"

# ------------------------------------------------------------------ runtime
SEED = 42
DTYPE = "float16"
# Ukuran batch untuk GPU 12 GB (skrip lama menargetkan 8 GB).
EVAL_BATCH_SIZE = 8
TRAIN_BATCH_SIZE = 2
TRAIN_GRAD_ACCUM = 8

# ------------------------------------------------------------------ resource (PC ini)
# Pakai seluruh resource: tidak ada cap VRAM/RAM, batch dipilih otomatis sesuai
# VRAM bebas, TF32 + expandable_segments aktif.
USE_FULL_RESOURCE = True
GPU_MEMORY_LIMIT_GIB = 11     # batas VRAM per proses (None = pakai semua). Sisakan ~1 GiB.
CPU_MEMORY_LIMIT_GIB = None   # None = tanpa batas RAM proses
MAX_BATCH = 16                # batas atas batch train


def running_in_notebook() -> bool:
    """True bila berjalan di Jupyter/IPython.

    Di Windows, DataLoader dengan num_workers>0 butuh guard `__main__` dan
    objek collator yang bisa di-pickle; di sel notebook keduanya tidak ada
    sehingga error 'worker exited unexpectedly' / bootstrapping.
    """
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except Exception:
        return False


# Worker hanya aktif di skrip CLI (train.py/train_multitask.py punya guard __main__).
NUM_WORKERS = 0 if running_in_notebook() else min(8, max(0, (os.cpu_count() or 8) - 1))
# Kalibrasi benchmark PC ini (MAX_LEN=512, grad checkpointing, 4-bit):
# reserved ~= OVERHEAD + PER_SAMPLE*batch. Batch 4 -> 4,2 GB; 8 -> 5,8 GB; 16 -> 8,5 GB.
# OVERHEAD sudah termasuk margin aman (~0,5 GB) agar tidak jatuh ke shared memory.
VRAM_OVERHEAD_GIB = 3.1
VRAM_PER_SAMPLE_GIB = 0.4


def set_alloc_conf():
    """Kurangi fragmentasi VRAM (harus dipanggil sebelum konteks CUDA dibuat)."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def apply_vram_limit():
    """Batasi allocator PyTorch ke GPU_MEMORY_LIMIT_GIB.

    Mencegah PyTorch memakai seluruh VRAM / melimpah ke shared memory; OOM akan
    muncul sebagai exception, bukan lambat 30x atau crash driver.
    """
    if GPU_MEMORY_LIMIT_GIB is None:
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        _free, total = torch.cuda.mem_get_info()
        total_gib = total / 1024 ** 3
        frac = min(1.0, float(GPU_MEMORY_LIMIT_GIB) / total_gib)
        torch.cuda.set_per_process_memory_fraction(frac, 0)
        print(f"[vram] batas proses {GPU_MEMORY_LIMIT_GIB} GiB / {total_gib:.1f} GiB "
              f"(fraction={frac:.3f})")
        return frac
    except Exception as e:
        print("[vram] gagal set batas:", e)
        return None


def enable_full_gpu():
    """Aktifkan TF32 + expandable_segments, lalu terapkan batas VRAM (bila di-set)."""
    set_alloc_conf()
    try:
        import torch
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass
    apply_vram_limit()


def max_memory():
    """Argumen max_memory untuk from_pretrained; None bila memakai full resource."""
    if GPU_MEMORY_LIMIT_GIB is None and CPU_MEMORY_LIMIT_GIB is None:
        return None
    mm = {}
    if GPU_MEMORY_LIMIT_GIB is not None:
        mm[0] = f"{GPU_MEMORY_LIMIT_GIB}GiB"
    mm["cpu"] = f"{CPU_MEMORY_LIMIT_GIB}GiB" if CPU_MEMORY_LIMIT_GIB else "64GiB"
    return mm


def recommended_batch(effective=16, max_batch=None):
    """(batch, grad_accum) terbesar yang aman berdasar VRAM bebas saat ini.

    Memakai full resource: batch dinaikkan selama VRAM masih cukup.
    """
    max_batch = MAX_BATCH if max_batch is None else max_batch
    free_gib = None
    try:
        import torch
        if torch.cuda.is_available():
            free_gib, _total = torch.cuda.mem_get_info()
            free_gib /= 1024 ** 3
    except Exception:
        free_gib = None
    if free_gib is not None and GPU_MEMORY_LIMIT_GIB is not None:
        free_gib = min(free_gib, float(GPU_MEMORY_LIMIT_GIB))
    if free_gib is None:
        b = min(4, max_batch)
    else:
        usable = max(0.0, free_gib - VRAM_OVERHEAD_GIB)
        guess = int(usable / VRAM_PER_SAMPLE_GIB)
        b = max(1, min(max_batch, guess))
        print(f"[resource] VRAM bebas {free_gib:.1f} GB -> batch maks ~{b}")
        for cand in (16, 12, 8, 6, 4, 2, 1):
            if cand <= b:
                b = cand
                break
    accum = max(1, round(effective / b))
    return b, accum


def cuda_available() -> bool:
    """True bila CUDA siap (untuk pesan diagnostik tanpa import torch di level modul)."""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def missing_paths() -> list:
    """Daftar path penting yang belum ada (untuk verifikasi setup)."""
    checks = {
        "model dasar": MODEL_DIR,
        "data kaggle train": DATA["kaggle_train"],
        "data kaggle test": DATA["kaggle_test"],
        "cache kaggle": KAGGLE_CACHE,
    }
    for name, path in ADAPTERS.items():
        checks[f"adapter {name}"] = path
    return [f"{name}: {p}" for name, p in checks.items() if not p.exists()]


def _main():
    print(f"PROJECT_DIR   : {PROJECT_DIR}")
    print(f"MODEL_DIR     : {MODEL_DIR} (exists={MODEL_DIR.exists()})")
    for name, path in ADAPTERS.items():
        print(f"  adapter {name:<8}: {path} (exists={path.exists()})")
    print(f"MERGED_DIR    : {MERGED_DIR} (exists={MERGED_DIR.exists()})")
    print(f"KAGGLE_CACHE  : {KAGGLE_CACHE} (exists={KAGGLE_CACHE.exists()})")
    print(f"CONDA_ENV     : {CONDA_ENV}")
    print(f"CONDA_PYTHON  : {CONDA_PYTHON} (exists={CONDA_PYTHON.exists()})")
    print(f"GPU           : {GPU_NAME} ({GPU_VRAM_GB} GB) | {TORCH_REQUIRED}")
    print(f"Batas VRAM    : {GPU_MEMORY_LIMIT_GIB if GPU_MEMORY_LIMIT_GIB is not None else 'tanpa batas'} GiB")
    print(f"CUDA tersedia : {cuda_available()}")
    missing = missing_paths()
    print("Path hilang   :")
    print("\n".join(f"  - {m}" for m in missing) if missing else "  (tidak ada)")


if __name__ == "__main__":
    _main()
