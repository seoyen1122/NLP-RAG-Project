# NLP-RAG-Project

Ewha + MMLU-Pro RAG Solver (Upstage Solar)

This repository contains a Colab notebook that builds a Retrieval-Augmented Generation (RAG) pipeline for:

Korean Ewha University regulations (학칙) QA, and

MMLU-Pro style English multiple-choice questions in:

Law

Philosophy

Psychology

Business / Economics

History

The system uses Upstage Solar models for both embeddings and LLM, combines textbook-like FAISS indices with Wikipedia-based retrieval, and runs majority voting over multiple CoT samples to improve accuracy.

Main notebook: final_v2.ipynb
Colab-friendly PDF export: final_v3.ipynb - Colab.pdf
