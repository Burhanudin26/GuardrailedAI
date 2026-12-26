"""Retriever taksonomi ICD-10-CM untuk mode RAG.

Indeks HANYA berisi 1.000 kode Top-1000 dan deskripsi kanoniknya.
Tidak ada narasi klinis (case/explanation) dari train/val yang diindeks.

Retriever:
  - "dense" : sentence-transformers BGE di CPU (default)
  - "bm25"  : BM25Okapi (rank_bm25), CPU, alternatif cepat
"""
from __future__ import annotations

import re
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parent
TAXONOMY_PATH = PKG / "data" / "icd10cm_top1000.csv"
DENSE_MODEL = os.environ.get("RAG_DENSE_MODEL", "BAAI/bge-base-en-v1.5")

_TOKEN_RE = re.compile(r"[a-z0-9]+")
try:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    _STOP = set(ENGLISH_STOP_WORDS)
except Exception:
    _STOP = set()

_CACHE: dict[str, "TaxonomyRetriever"] = {}


def tokenize(text: str) -> list[str]:
    """Token sederhana untuk BM25; buang stopword dan token 1 karakter."""
    return [t for t in _TOKEN_RE.findall(str(text).lower())
            if len(t) > 1 and t not in _STOP]


class TaxonomyRetriever:
    def __init__(self, retriever: str = "bm25", top_k: int = 10,
                 taxonomy_path: str | Path | None = None):
        self.retriever = str(retriever).lower()
        self.top_k = int(top_k)
        self.path = Path(taxonomy_path) if taxonomy_path else TAXONOMY_PATH
        self.df = pd.read_csv(self.path, dtype={"code": str})
        self.df["code"] = self.df["code"].str.strip()
        self.df["description"] = self.df["description"].fillna("").astype(str).str.strip()
        if len(self.df) != 1000:
            raise ValueError(f"taksonomi harus 1.000 kode, ditemukan {len(self.df)}")
        if self.df["code"].duplicated().any():
            raise ValueError("kode duplikat di taksonomi")
        if (self.df["description"] == "").any():
            raise ValueError("ada deskripsi kosong di taksonomi")
        self.codes = self.df["code"].tolist()
        self.descriptions = self.df["description"].tolist()
        self._index = None

        if self.retriever == "bm25":
            from rank_bm25 import BM25Okapi
            corpus = [tokenize(d) for d in self.descriptions]
            self._index = BM25Okapi(corpus)
        elif self.retriever == "dense":
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(DENSE_MODEL, device="cpu")
            safe = DENSE_MODEL.replace("/", "__")
            cache = PKG / "data" / f"taxonomy_index_{safe}.npy"
            if cache.exists():
                emb = np.load(cache)
                if emb.shape[0] == len(self.codes):
                    self._index = emb
                else:
                    self._index = None
            if self._index is None:
                self._index = self._model.encode(
                    self.descriptions, batch_size=64, normalize_embeddings=True,
                    show_progress_bar=False, convert_to_numpy=True)
                np.save(cache, self._index)
        else:
            raise ValueError(f"retriever tidak dikenal: {self.retriever} (pakai 'bm25'/'dense')")

    def retrieve(self, case: str, k: int | None = None) -> list[tuple[str, str, float]]:
        """Kembalikan [(code, description, score), ...] urut skor menurun."""
        kk = min(int(k or self.top_k), len(self.codes))
        if self.retriever == "bm25":
            scores = np.asarray(self._index.get_scores(tokenize(case)), dtype=float)
        elif self.retriever == "dense":
            q = self._model.encode([str(case)], normalize_embeddings=True,
                                   show_progress_bar=False, convert_to_numpy=True)[0]
            scores = np.asarray(self._index @ q, dtype=float)
        else:
            raise RuntimeError(self.retriever)
        idx = np.argsort(scores)[::-1][:kk]
        return [(self.codes[i], self.descriptions[i], float(scores[i])) for i in idx]

    def timed_retrieve(self, case: str, k: int | None = None):
        t0 = time.perf_counter()
        cand = self.retrieve(case, k)
        return cand, (time.perf_counter() - t0) * 1000.0


def get_retriever(retriever: str = "bm25", top_k: int = 10) -> TaxonomyRetriever:
    key = str(retriever).lower()
    if key not in _CACHE:
        _CACHE[key] = TaxonomyRetriever(key, top_k=top_k)
    else:
        _CACHE[key].top_k = int(top_k)
    return _CACHE[key]
