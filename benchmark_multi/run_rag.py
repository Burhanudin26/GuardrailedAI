"""Jalankan mode RAG (taxonomy-only) pada FiscaAI top-200.

    python run_rag.py
    python run_rag.py --models llama31_8b mistral_7b openbiollm_8b --rag-k 5
    python run_rag.py --retriever bm25
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from benchlib import MODELS, RAG_RETRIEVER, RAG_TOP_K, run_notebook


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["llama31_8b", "mistral_7b", "openbiollm_8b",
                             "qwen25_7b", "phi4_base"],
                    choices=list(MODELS))
    ap.add_argument("--dataset", default="fiscaai_top200", choices=["fiscaai_top200"])
    ap.add_argument("--rag-k", type=int, default=RAG_TOP_K)
    ap.add_argument("--retriever", default=RAG_RETRIEVER, choices=["dense", "bm25"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for mk in args.models:
        run_notebook(mk, args.dataset, modes=("rag",), force=args.force,
                     rag_top_k=args.rag_k, rag_retriever=args.retriever)


if __name__ == "__main__":
    main()
