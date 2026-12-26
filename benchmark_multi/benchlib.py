"""Library benchmark multi-model (zero-shot & few-shot) untuk eksperimen ICD-10.

Dipakai oleh 43 notebook tipis: 36 benchmark zero/few + 7 runner RAG.

Contoh CLI:
    python benchlib.py --model mistral_7b --dataset fiscaai_top200
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PKG = Path(__file__).resolve().parent
DATA = PKG / "data"
RESULTS = PKG / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------- registries
MODELS = {
    "mistral_7b": dict(
        label="Mistral-7B-Instruct-v0.3",
        hf="mistralai/Mistral-7B-Instruct-v0.3",
        style="chat", params="7B"),
    "qwen25_7b": dict(
        label="Qwen2.5-7B-Instruct",
        hf="Qwen/Qwen2.5-7B-Instruct",
        style="chat", params="7B"),
    "llama31_8b": dict(
        label="Llama-3.1-8B-Instruct",
        # akses via token HF (lisensi Meta sudah disetujui akun pemilik token)
        hf="meta-llama/Llama-3.1-8B-Instruct",
        style="chat", params="8B", need_token=True),
    "phi4_base": dict(
        label="Phi-4-mini-instruct (base)",
        hf="microsoft/Phi-4-mini-instruct",
        style="chat", params="3.8B"),
    "phi4_ft": dict(
        label="Phi-4-mini (FT FiscaAI top-1000, proposed)",
        hf="microsoft/Phi-4-mini-instruct",
        style="plain", params="3.8B", adapter="fiscaai_top1000"),
    "medgemma_4b": dict(
        label="MedGemma-4B-IT (Google)",
        hf="google/medgemma-4b-it",
        style="chat_gemma", params="4B", loader="image-text",
        need_token=True, gated=True),
    "openbiollm_8b": dict(
        label="OpenBioLLM-Llama3-8B",
        hf="aaditya/Llama3-OpenBioLLM-8B",
        style="chat_llama3", params="8B"),
    "biomistral_7b": dict(
        label="BioMistral-7B-DARE",
        hf="BioMistral/BioMistral-7B-DARE",
        style="chat_mistral", params="7B",
        fallback="BioMistral/BioMistral-7B"),
    "meditron3_8b": dict(
        label="Meditron3-8B (EPFL)",
        hf="EPFLiGHT/Meditron3-8B",
        style="chat_llama3", params="8B",
        need_token=True, gated=True),
}

DATASETS = {
    "fiscaai_top200": dict(
        label="FiscaAI top-200",
        test="fiscaai_top200_test.csv",
        fewshot="fewshot_fiscaai_top200.json",
        level="code", max_rows=400),
    "medsynth": dict(
        label="MedSynth (502 kategori)",
        test="medsynth_test.csv",
        fewshot="fewshot_medsynth.json",
        level="category", max_rows=300),
    "nisten": dict(
        label="nisten/opus5-5 (kasus pasien virtual)",
        test="nisten_test.csv",
        fewshot="fewshot_nisten.json",
        level="code", max_rows=300),
    "liveclin": dict(
        label="AQ-MedAI/LiveClin",
        test="liveclin_test.csv",
        fewshot="fewshot_liveclin.json",
        level="category", max_rows=300),
}

MODES = ("zeroshot", "fewshot")
ALL_MODES = ("zeroshot", "fewshot", "rag")

# ------------------------- RAG (taxonomy-only) -------------------------
RAG_RETRIEVER = "dense"       # "dense" (BGE, CPU) atau "bm25"
RAG_TOP_K = 10
RAG_MAX_NEW = 32
RAG_INSTRUCTION = (
    "Select the single best ICD-10-CM code for the clinical case from the candidate list. "
    "Only choose one of the candidates. Output only the code, with no explanation."
)

SYSTEM = ("You are an expert medical coder. Given a clinical case, output only the single "
          "most appropriate ICD-10-CM code, with no explanation.")
INSTRUCTION = "Assign the correct ICD-10-CM code for the clinical case below."
CODE_RE = re.compile(r"\b([A-Z]\d{1,3}(?:\.[A-Z0-9]{0,4})?)\b")

# ----------------------------------------------------------------- runtime knobs
MAX_INPUT_TOKENS = 4096
MAX_NEW_TOKENS = 16
BATCH_GEN = 8
N_FEWSHOT = 5
SEED = 42
SKIP_EXISTING = True
VERBOSE = True
PROGRESS = True       # tampilkan progress bar (tqdm) saat generate

# pengukuran waktu 3 tugas (dipakai di semua notebook)
MEASURE_TIMING = True
TIMING_N = 32          # baris per tugas (subsample) untuk pengukuran waktu
TIMING_MAX_NEW = 64    # anggaran token output yang sama untuk ketiga tugas

PROMPT_CODES2CASE = ("Write a short clinical note for a patient with {codes} ({diagnosis}) "
                     "without explicitly mentioning the diagnosis name.\nNote:")
PROMPT_CASE2EXPL = "Explain why this clinical case is coded as {codes} ({diagnosis}):\n{case}\nExplanation:"


def log(*a):
    print(*a, flush=True)


def norm_code(s):
    s = str(s or "").strip().upper().replace('"', "").replace("'", "")
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".")


def parse_code(text):
    t = str(text or "").upper().replace("`", "")
    t = re.sub(r"([A-Z])\s+(?=\d)", r"\1", t)
    t = re.sub(r"(?<=\d)\s*\.\s*(?=[A-Z0-9])", ".", t)
    m = CODE_RE.search(t)
    return norm_code(m.group(1)) if m else ""


# ----------------------------------------------------------------- model loading
def _model_sources(key):
    """Folder lokal khusus model ini (bila ada), lalu repo HF."""
    m = MODELS[key]
    cands = []
    names = [Path(m["hf"]).name]
    if key.startswith("phi4"):
        names = ["Phi-4-mini-instruct-medic", "Phi-4-mini-instruct"]
    for name in names:
        p = ROOT / "models" / name
        if (p / "config.json").exists():
            cands.append(str(p))
    cands.append(m["hf"])
    if m.get("fallback"):
        cands.append(m["fallback"])
    return cands


def adapter_path(key):
    m = MODELS[key]
    if not m.get("adapter"):
        return None
    name = m["adapter"]
    short = name.replace("fiscaai_", "")
    for p in (ROOT / f"medical-coding-llm-fiscaai-phi4_revised_v2_{short}",
              ROOT / "trained_models" / name,
              ROOT / f"medical-coding-llm-fiscaai-phi4_revised_v2_{name}"):
        if (p / "adapter_config.json").exists():
            return p
    raise FileNotFoundError(
        f"adapter '{name}' tidak ditemukan "
        f"(cari di medical-coding-llm-fiscaai-phi4_revised_v2_{short}/ atau trained_models/{name}/)"
    )


VRAM_MIN_GB = {"3.8B": 6.0, "4B": 6.0, "7B": 7.5, "8B": 8.0}


def gpu_report(tag="pre-run", need_gb=None, strict=True):
    """Cek VRAM sebelum load model; hentikan run bila ruang tidak cukup.

    Windows WDDM tidak memberi OOM saat VRAM penuh, tetapi memakai shared system
    memory sehingga inferensi bisa 50-100x lebih lambat. Karena itu run dengan
    VRAM bebas di bawah kebutuhan model sengaja digagalkan lebih awal.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            log(f"[gpu {tag}] CUDA tidak tersedia")
            return
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        free, total = torch.cuda.mem_get_info()
        alloc = torch.cuda.memory_allocated()
        free_gb = free / 1024**3
        need = 8.0 if need_gb is None else float(need_gb)
        log(f"[gpu {tag}] {torch.cuda.get_device_name(0)} | "
            f"free {free_gb:.1f} GB / {total/1024**3:.1f} GB | "
            f"allocated proses ini {alloc/1024**3:.1f} GB | butuh >= {need:.1f} GB")
        if alloc > 1.5e9:
            log("[gpu][WARN] Masih ada model/tensor lain di VRAM proses ini. "
                "Restart kernel sebelum menjalankan model berikutnya.")
        if free_gb < need:
            msg = (f"VRAM bebas {free_gb:.1f} GB < {need:.1f} GB yang dibutuhkan. "
                   "Jalankan hanya satu model per kernel: tutup/restart kernel notebook lain "
                   "(VS Code: Restart Kernel), tutup aplikasi GPU berat (iCUE/NVIDIA overlay), "
                   "lalu pastikan `nvidia-smi` menunjukkan < 1 GB terpakai.")
            log(f"[gpu][STOP] {msg}")
            if strict and os.environ.get("ALLOW_LOW_VRAM", "0") != "1":
                raise RuntimeError(msg + " Set ALLOW_LOW_VRAM=1 untuk memaksa (tidak disarankan).")
    except RuntimeError:
        raise
    except Exception as e:
        log(f"[gpu {tag}] gagal cek: {e}")


def gpu_free_gib():
    try:
        import torch
        if torch.cuda.is_available():
            f, _t = torch.cuda.mem_get_info()
            return f / 1024 ** 3
    except Exception:
        pass
    return 0.0


def free(*objs):
    for o in objs:
        try:
            del o
        except Exception:
            pass
    gc.collect()
    try:
        import torch
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    except Exception:
        pass


def load_model(key):
    """Return (tok, model, meta) atau (None, None, meta) bila gagal."""
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    meta = {"key": key, **{k: v for k, v in MODELS[key].items() if k != "fallback"}}
    ad = adapter_path(key) if MODELS[key].get("adapter") else None
    meta["adapter"] = str(ad) if ad else None
    meta["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    meta["loaded"] = False

    last_err = None
    for src in _model_sources(key):
        try:
            try:
                tok = AutoTokenizer.from_pretrained(src, trust_remote_code=False)
            except Exception:
                # sebagian model multimodal hanya menyediakan processor
                from transformers import AutoProcessor
                proc = AutoProcessor.from_pretrained(src, trust_remote_code=False)
                tok = getattr(proc, "tokenizer", proc)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token or tok.unk_token
            tok.padding_side = "left"
            cfg = AutoConfig.from_pretrained(src, trust_remote_code=False)
            if getattr(cfg, "auto_map", None):
                cfg.auto_map = {}
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                     bnb_4bit_use_double_quant=True,
                                     bnb_4bit_compute_dtype=torch.bfloat16)
            if MODELS[key].get("loader") == "image-text":
                from transformers import AutoModelForImageTextToText
                model = AutoModelForImageTextToText.from_pretrained(
                    src, config=cfg, quantization_config=bnb,
                    device_map={"": 0}, trust_remote_code=False)
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    src, config=cfg, quantization_config=bnb,
                    device_map={"": 0}, trust_remote_code=False)
            if ad is not None:
                model = PeftModel.from_pretrained(model, str(ad), is_trainable=False)
            model.eval()
            model.config.use_cache = True
            meta.update({"loaded": True, "resolved": src})
            log(f"[load] {MODELS[key]['label']} <- {src}" + (f" + adapter {ad.name}" if ad else ""))
            return tok, model, meta
        except Exception as e:
            last_err = e
            msg = str(e)[:140]
            log(f"[load] gagal {src}: {type(e).__name__}: {msg}")
            free()
    meta["error"] = f"{type(last_err).__name__}: {str(last_err)[:200]}"
    if MODELS[key].get("need_token"):
        log("       Repo gated: login `huggingface-cli login` dan pastikan akun sudah menerima\n"
            "       lisensi/terms repo tersebut di halaman Hugging Face-nya.")
    return None, None, meta


# ----------------------------------------------------------------- prompts
def _examples_block(examples):
    parts = []
    for i, ex in enumerate(examples, 1):
        parts.append(f"Example {i}\nCase: {ex['case']}\nCode: {ex['code']}")
    return "\n\n".join(parts)


def wrap_user(tok, user_text, style):
    """Bungkus teks tugas sesuai format chat model.

    style:
      - chat          : template native tokenizer (Mistral/Qwen/Llama/Phi-4)
      - chat_llama3   : format Llama-3 (OpenBioLLM, Meditron3)
      - chat_mistral  : format Mistral Instruct v0.1 (BioMistral-DARE)
      - chat_gemma    : format Gemma (MedGemma)
      - plain         : prompt polos (Phi-4 FT)
    """
    user_text = str(user_text)
    if style == "plain":
        return f"{SYSTEM}\n{user_text}"
    if style == "chat_llama3":
        return (
            "<|begin_of_text|>"
            f"<|start_header_id|>system<|end_header_id|>\n\n{SYSTEM}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n{user_text}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    if style == "chat_mistral":
        return f"[INST] {SYSTEM}\n\n{user_text} [/INST]"
    if style == "chat_gemma":
        return (
            f"<start_of_turn>user\n{SYSTEM}\n\n{user_text}<end_of_turn>\n"
            "<start_of_turn>model\n"
        )
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_text}]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return f"<|system|>\n{SYSTEM}\n<|user|>\n{user_text}\n<|assistant|>\n"


def build_prompt(tok, case, style, examples=None):
    user = INSTRUCTION + ("\n\n" + _examples_block(examples) if examples else "") + \
           f"\n\nCase: {case}\nCode:"
    return wrap_user(tok, user, style)


def build_rag_prompt(tok, case, candidates, style):
    """Prompt RAG: kandidat (code, description) dari taksonomi Top-1000."""
    lines = "\n".join(f"- {c}: {d}" for c, d, _ in candidates)
    user = (f"{RAG_INSTRUCTION}\n\nCandidates:\n{lines}\n\n"
            f"Case: {case}\nCode:")
    return wrap_user(tok, user, style)


class _DummyBar:
    def update(self, n=1): pass
    def set_postfix(self, **k): pass
    def close(self): pass


def _bar(total, desc, leave=False):
    """Progress bar tqdm; fallback ke dummy bila PROGRESS=False / tqdm tidak ada."""
    if not PROGRESS:
        return _DummyBar()
    try:
        from tqdm.auto import tqdm
        return tqdm(total=int(total), desc=str(desc), unit="row",
                    leave=leave, dynamic_ncols=True)
    except Exception:
        return _DummyBar()


def generate(model, tok, prompts, max_new=MAX_NEW_TOKENS, batch_size=BATCH_GEN,
             stop_after_code=True, desc=None, return_times=False):
    """stop_after_code=False dipakai untuk tugas generatif (note/explanation).

    return_times=True -> (outputs, generation_ms_per_row). Waktu diukur hanya
    di sekitar model.generate() dan dibagi rata per baris dalam batch.
    """
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class StopAfterCode(StoppingCriteria):
        def __init__(self, tokenizer, prompt_len):
            self.tok, self.plen = tokenizer, int(prompt_len)

        def __call__(self, input_ids, scores, **kwargs):
            gen = input_ids[:, self.plen:]
            if gen.shape[1] == 0:
                return False
            text = self.tok.decode(gen[0], skip_special_tokens=True)
            m = CODE_RE.search(text.upper())
            if m is None:
                return "\n" in text
            return ("\n" in text[m.end():]) or len(text) > 24

    eos = model.generation_config.eos_token_id
    eos_ids = list(eos if isinstance(eos, (list, tuple)) else [eos])
    eos_ids.append(tok.eos_token_id)
    # token penutup chat yang tidak selalu terdaftar sebagai eos di generation_config
    for t in ("<|eot_id|>", "<end_of_turn>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(t)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", None):
            eos_ids.append(tid)
    eos_ids = sorted(set(int(x) for x in eos_ids if x is not None))
    device = next(model.parameters()).device
    outs, times, i, bs = [], [], 0, max(1, int(batch_size))
    bar = _bar(len(prompts), desc or "generate")
    try:
        while i < len(prompts):
            chunk = prompts[i:i + bs]
            try:
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                          max_length=MAX_INPUT_TOKENS)
                enc = {k: v.to(device) for k, v in enc.items()}
                start = enc["input_ids"].shape[1]
                gen_kw = {}
                if stop_after_code:
                    gen_kw["stopping_criteria"] = StoppingCriteriaList([StopAfterCode(tok, start)])
                t0 = time.perf_counter()
                with torch.inference_mode():
                    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                         eos_token_id=eos_ids, pad_token_id=tok.pad_token_id,
                                         **gen_kw)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                outs.extend([tok.decode(r, skip_special_tokens=True).strip()
                             for r in out[:, start:]])
                times.extend([dt_ms / max(1, len(chunk))] * len(chunk))
                i += len(chunk)
                bar.update(len(chunk))
                bar.set_postfix(batch=bs)
            except torch.cuda.OutOfMemoryError:
                free()
                if bs <= 1:
                    raise
                bs //= 2
                log(f"  [OOM] batch -> {bs}")
    finally:
        bar.close()
    return (outs, times) if return_times else outs


# ----------------------------------------------------------------- metrics
def bootstrap_ci(arr, n=2000, seed=SEED):
    a = np.asarray(arr, dtype=float)
    if len(a) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    means = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(n)]
    return float(a.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def metrics(df):
    from sklearn.metrics import precision_recall_fscore_support

    gold = df["gold"].astype(str).map(norm_code)
    pred = df["pred"].astype(str).map(norm_code)
    exact = [(g == p and p != "") for g, p in zip(gold, pred)]
    cat = [(g[:3] == p[:3] and p != "") for g, p in zip(gold, pred)]
    chp = [(g[:1] == p[:1] and p != "") for g, p in zip(gold, pred)]
    pre = [(p != "" and (g.startswith(p) or p.startswith(g))) for g, p in zip(gold, pred)]
    mean, lo, hi = bootstrap_ci(exact)

    yt = gold.replace("", "UNKNOWN")
    yp = pred.replace("", "UNKNOWN")
    p_mi, r_mi, f_mi, _ = precision_recall_fscore_support(yt, yp, average="micro", zero_division=0)
    p_ma, r_ma, f_ma, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)

    return {
        "n": int(len(df)),
        "n_codes_gold": int(gold.nunique()),
        "exact": float(np.mean(exact)), "exact_ci_lo": lo, "exact_ci_hi": hi,
        "category": float(np.mean(cat)),
        "chapter": float(np.mean(chp)),
        "prefix": float(np.mean(pre)),
        "precision_micro": float(p_mi), "recall_micro": float(r_mi), "f1_micro": float(f_mi),
        "precision_macro": float(p_ma), "recall_macro": float(r_ma), "f1_macro": float(f_ma),
        "parse_failure": float(np.mean([p == "" for p in pred])),
        "latency_ms": float(df["latency_ms"].median()) if "latency_ms" in df else float("nan"),
    }


def per_code_table(df):
    """Tabel per kode: support, precision, recall, f1, pred_count (urut support desc, f1 asc)."""
    gold = df["gold"].astype(str).map(norm_code)
    pred = df["pred"].astype(str).map(norm_code)
    rows = []
    for c in sorted(set(gold)):
        sup = int((gold == c).sum())
        pc = int((pred == c).sum())
        tp = int(((gold == c) & (pred == c)).sum())
        p = tp / pc if pc else 0.0
        r = tp / sup if sup else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        rows.append({"code": c, "support": sup, "pred_count": pc,
                     "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
                     "exact": round(tp / sup, 4) if sup else 0.0})
    return (pd.DataFrame(rows)
            .sort_values(["support", "f1"], ascending=[False, True])
            .reset_index(drop=True))


def run_one_rag(model, tok, model_key, dataset_key, df, style, retriever,
                k=RAG_TOP_K, max_new=RAG_MAX_NEW):
    """Mode RAG: retrieval taksonomi per baris + generasi kode."""
    out_path = RESULTS / f"{model_key}__{dataset_key}__rag.csv"
    if out_path.exists() and SKIP_EXISTING:
        log(f"  [skip] {out_path.name} sudah ada")
        return pd.read_csv(out_path)

    prompts, ret_ms, cand_list, hits, ranks = [], [], [], [], []
    for case, gold in zip(df["case"], df["gold"]):
        cand, ms = retriever.timed_retrieve(str(case), k=int(k))
        codes = [c for c, _, _ in cand]
        g = norm_code(gold)
        rank = next((i + 1 for i, c in enumerate(codes) if norm_code(c) == g), 0)
        prompts.append(build_rag_prompt(tok, str(case), cand, style))
        ret_ms.append(float(ms))
        cand_list.append(cand)
        hits.append(int(rank > 0))
        ranks.append(int(rank))

    t0 = time.perf_counter()
    raws, gen_ms = generate(model, tok, prompts, max_new=max_new,
                            stop_after_code=True, return_times=True,
                            desc=f"{model_key} | {dataset_key} | rag")
    total_ms = (time.perf_counter() - t0) * 1000.0
    log(f"    retrieval {np.median(ret_ms):.1f} ms/baris | "
        f"generation {np.median(gen_ms):.1f} ms/baris | "
        f"total {total_ms / max(1, len(prompts)):.1f} ms/baris")
    try:
        import torch
        if torch.cuda.is_available():
            log(f"    GPU peak allocated {torch.cuda.max_memory_allocated()/1024**3:.1f} GB "
                f"| reserved {torch.cuda.max_memory_reserved()/1024**3:.1f} GB")
    except Exception:
        pass
    preds = [parse_code(r) for r in raws]
    out = pd.DataFrame({
        "row_index": range(len(df)),
        "case": df["case"].tolist(),
        "gold": df["gold"].tolist(),
        "pred": preds,
        "raw": raws,
        "retrieval_ms": ret_ms,
        "generation_ms": gen_ms,
        "total_latency_ms": [a + b for a, b in zip(ret_ms, gen_ms)],
        "retrieved_codes": [json.dumps([c for c, _, _ in cand]) for cand in cand_list],
        "retrieved_descriptions": [json.dumps([d for _, d, _ in cand]) for cand in cand_list],
        "retrieved_scores": [json.dumps([round(s, 6) for _, _, s in cand]) for cand in cand_list],
        "gold_rank": ranks,
        "retrieval_hit": hits,
        "retrieval_recall_at_k": float(np.mean(hits)),
        "latency_ms": [a + b for a, b in zip(ret_ms, gen_ms)],
        "retriever": retriever.retriever,
        "rag_k": int(k),
    })
    out.to_csv(out_path, index=False)
    return out


def measure_timing(model, tok, df, style, n=TIMING_N, max_new=TIMING_MAX_NEW):
    """Ukur waktu generasi 3 tugas pada subsample yang sama (anggaran token identik)."""
    sub = df.sample(min(n, len(df)), random_state=SEED).reset_index(drop=True)
    tasks = {
        "case2codes": [build_prompt(tok, c, style) for c in sub["case"]],
        "codes2case": [wrap_user(tok, PROMPT_CODES2CASE.format(
            codes=str(r["gold"]), diagnosis=str(r.get("diagnosis", ""))), style)
            for _, r in sub.iterrows()],
        "case2expl": [wrap_user(tok, PROMPT_CASE2EXPL.format(
            case=str(r["case"]), codes=str(r["gold"]),
            diagnosis=str(r.get("diagnosis", ""))), style)
            for _, r in sub.iterrows()],
    }
    out = {}
    for task, prompts in tasks.items():
        t0 = time.time()
        raws = generate(model, tok, prompts, max_new=max_new, batch_size=BATCH_GEN,
                        stop_after_code=(task == "case2codes"),
                        desc=f"timing | {task}")
        dt = time.time() - t0
        n_out = sum(len(tok(r, add_special_tokens=False)["input_ids"]) for r in raws)
        out[task] = {
            "n": int(len(sub)), "max_new_tokens": int(max_new),
            "seconds": round(float(dt), 2),
            "ms_per_row": round(float(dt) * 1000 / max(1, len(sub)), 1),
            "tokens_per_s": round(float(n_out) / max(dt, 1e-9), 1),
            "mean_output_tokens": round(float(n_out) / max(1, len(sub)), 1),
        }
    return out


# ----------------------------------------------------------------- run
def load_dataset(key):
    d = DATASETS[key]
    df = pd.read_csv(DATA / d["test"])
    df = df[df["case"].astype(str).str.len() > 20].reset_index(drop=True)
    if d.get("max_rows") and len(df) > d["max_rows"]:
        df = df.sample(int(d["max_rows"]), random_state=SEED).reset_index(drop=True)
    examples = None
    fp = DATA / d["fewshot"]
    if fp.exists():
        examples = json.loads(fp.read_text(encoding="utf-8"))[:N_FEWSHOT]
    return df, examples


def _summary_path():
    return RESULTS / "summary.json"


def _update_summary(entry):
    p = _summary_path()
    cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    cur[f"{entry['model']}__{entry['dataset']}__{entry['mode']}"] = entry
    p.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")


def run_one(model, tok, model_key, dataset_key, mode, df, examples, style):
    out_path = RESULTS / f"{model_key}__{dataset_key}__{mode}.csv"
    if out_path.exists() and SKIP_EXISTING:
        log(f"  [skip] {out_path.name} sudah ada")
        return pd.read_csv(out_path)

    prompts = [build_prompt(tok, c, style, examples if mode == "fewshot" else None)
               for c in df["case"]]
    t0 = time.time()
    raws = generate(model, tok, prompts, desc=f"{model_key} | {dataset_key} | {mode}")
    lat = (time.time() - t0) * 1000 / max(1, len(prompts))
    preds = [parse_code(r) for r in raws]
    out = pd.DataFrame({"case": df["case"], "gold": df["gold"], "pred": preds,
                        "raw": raws, "latency_ms": lat})
    out.to_csv(out_path, index=False)
    return out


def run_notebook(model_key, dataset_key, modes=MODES, force=False, progress=True,
                 rag_top_k=None, rag_retriever=None):
    global SKIP_EXISTING, PROGRESS
    assert model_key in MODELS, model_key
    assert dataset_key in DATASETS, dataset_key
    assert set(modes).issubset(ALL_MODES), modes
    if "rag" in modes and dataset_key != "fiscaai_top200":
        raise ValueError("mode 'rag' saat ini hanya untuk dataset fiscaai_top200")
    if force:
        SKIP_EXISTING = False
    PROGRESS = bool(progress)
    rag_top_k = int(RAG_TOP_K if rag_top_k is None else rag_top_k)
    rag_retriever = str(RAG_RETRIEVER if rag_retriever is None else rag_retriever).lower()

    df, examples = load_dataset(dataset_key)
    log(f"\n=== {MODELS[model_key]['label']} × {DATASETS[dataset_key]['label']} ===")
    log(f"    n={len(df)} | level={DATASETS[dataset_key]['level']} | "
        f"few-shot={len(examples) if examples else 0} contoh | mode={modes}"
        + (f" | rag={rag_retriever}@k{rag_top_k}" if "rag" in modes else ""))

    gpu_report(f"{model_key}/{dataset_key}",
               need_gb=VRAM_MIN_GB.get(MODELS[model_key].get("params"), 8.0))
    tok, model, meta = load_model(model_key)
    if model is None:
        log("[gagal] model tidak bisa dimuat. Lihat pesan di atas.")
        return pd.DataFrame([{"model": model_key, "dataset": dataset_key, "status": "load_failed",
                              "error": meta.get("error", "")}])

    style = MODELS[model_key]["style"]
    retriever = None
    if "rag" in modes:
        from rag_taxonomy import get_retriever
        log(f"  [rag] menyiapkan retriever {rag_retriever} (top_k={rag_top_k}) ...")
        retriever = get_retriever(rag_retriever, top_k=rag_top_k)
        log(f"  [rag] indeks {len(retriever.codes)} kode taksonomi (tanpa narasi train)")

    timing, timing_file = None, None
    if MEASURE_TIMING and any(m != "rag" for m in modes):
        log("  [timing] mengukur waktu 3 tugas (case2codes / codes2case / case2expl) ...")
        timing = measure_timing(model, tok, df, style)
        timing_file = RESULTS / f"timing_{model_key}__{dataset_key}.json"
        timing_file.write_text(json.dumps(timing, indent=2), encoding="utf-8")
        for t, v in timing.items():
            log(f"    {t:10s} {v['ms_per_row']:8.1f} ms/baris | {v['tokens_per_s']:6.1f} tok/s "
                f"| ~{v['mean_output_tokens']:.0f} token output")

    rows = []
    def _rel(q):
        return str(q.relative_to(PKG)) if str(q).startswith(str(PKG)) else str(q)
    try:
        for mode in modes:
            log(f"  [{mode}] generating ...")
            if mode == "rag":
                out = run_one_rag(model, tok, model_key, dataset_key, df, style,
                                  retriever, k=rag_top_k)
            else:
                out = run_one(model, tok, model_key, dataset_key, mode, df, examples, style)
            m = metrics(out)
            pc = per_code_table(out)
            pc_file = RESULTS / f"per_code_{model_key}__{dataset_key}__{mode}.csv"
            pc.to_csv(pc_file, index=False)

            rag_fields = {}
            if mode == "rag":
                rag_fields = {
                    "retriever": retriever.retriever,
                    "rag_k": int(rag_top_k),
                    "retrieval_recall_at_k": float(out["retrieval_hit"].mean()),
                    "retrieval_ms_p50": float(out["retrieval_ms"].median()),
                    "generation_ms_p50": float(out["generation_ms"].median()),
                    "total_latency_ms_p50": float(out["total_latency_ms"].median()),
                }
            entry = {"model": model_key, "dataset": dataset_key, "mode": mode,
                     "model_label": MODELS[model_key]["label"],
                     "dataset_label": DATASETS[dataset_key]["label"],
                     "level": DATASETS[dataset_key]["level"],
                     "style": style, **m, **rag_fields,
                     "timing": timing,
                     "timing_file": _rel(timing_file) if timing_file else None,
                     "per_code_file": _rel(pc_file),
                     "saved": _rel(RESULTS / f'{model_key}__{dataset_key}__{mode}.csv')}
            _update_summary(entry)
            rows.append(entry)
            log(f"    exact {m['exact']:.1%} [{m['exact_ci_lo']:.1%}-{m['exact_ci_hi']:.1%}] | "
                f"F1 micro {m['f1_micro']:.3f} macro {m['f1_macro']:.3f} | "
                f"category {m['category']:.1%} | chapter {m['chapter']:.1%} | "
                f"parse-fail {m['parse_failure']:.1%} | {m['latency_ms']:.0f} ms/baris")
            if mode == "rag":
                log(f"    recall@{rag_top_k} {rag_fields['retrieval_recall_at_k']:.1%} | "
                    f"retrieval p50 {rag_fields['retrieval_ms_p50']:.1f} ms | "
                    f"generation p50 {rag_fields['generation_ms_p50']:.1f} ms | "
                    f"total p50 {rag_fields['total_latency_ms_p50']:.1f} ms")
    finally:
        model = None
        tok = None
        free()

    res = pd.DataFrame(rows)
    if not res.empty:
        for col, fmt in (("exact", "{:.1%}"), ("f1_macro", "{:.3f}")):
            pivot = res.pivot_table(index=["model_label", "dataset_label"],
                                    columns="mode", values=col, aggfunc="first")
            log(f"\n[{col}]")
            log(pivot.to_string(float_format=fmt.format))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(ALL_MODES))
    ap.add_argument("--rag-k", type=int, default=RAG_TOP_K)
    ap.add_argument("--retriever", choices=["bm25", "dense"], default=RAG_RETRIEVER)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    run_notebook(args.model, args.dataset, tuple(args.modes), force=args.force,
                 rag_top_k=args.rag_k, rag_retriever=args.retriever)


if __name__ == "__main__":
    main()
