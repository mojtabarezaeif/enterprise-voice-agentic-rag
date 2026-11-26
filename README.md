# 🎙️ Enterprise Voice-Enabled Agentic RAG Assistant

<p align="center">
  <img src="https://img.shields.io/badge/LangGraph-Agentic%20Flow-blue?style=for-the-badge&logo=langchain" alt="LangGraph">
  <img src="https://img.shields.io/badge/Qwen2.5-3B%20Instruct-orange?style=for-the-badge&logo=huggingface" alt="Qwen">
  <img src="https://img.shields.io/badge/Qdrant-Vector%20Search-red?style=for-the-badge&logo=qdrant" alt="Qdrant">
  <img src="https://img.shields.io/badge/Whisper-STT-green?style=for-the-badge&logo=openai" alt="Whisper">
  <img src="https://img.shields.io/badge/Gradio-Web%20UI-yellow?style=for-the-badge&logo=gradio" alt="Gradio">
</p>

A production-grade, bilingual (English/Persian) **Voice-Enabled Agentic RAG (Retrieval-Augmented Generation)** assistant built for enterprise environments. This project features self-corrective retrieval loops, query optimization, hallucination auditing, and a seamless voice-to-voice pipeline, fully optimized to run efficiently within memory constraints (e.g., Google Colab T4 GPU).

---

## 🚀 Key Features

* **Agentic Self-Correction (LangGraph):** Implements dynamic query rewriting, document relevance grading, and strict hallucination auditing nodes.
* **Hybrid Retrieval Engine:** Combines dense vector search (`Qdrant` + `SentenceTransformers`) with sparse search (`BM25`) and Reciprocal Rank Fusion (RRF).
* **Bilingual Voice Pipeline:** 
  * **Speech-to-Text (STT):** Powered by OpenAI Whisper for accurate Persian and English transcription.
  * **Text-to-Speech (TTS):** Integrated with Google TTS (`gTTS`) for natural voice response synthesis.
* **Local LLM Integration:** Utilizes `Qwen/Qwen2.5-3B-Instruct` quantized in 4-bit (`bitsandbytes`) via Hugging Face `transformers`, strictly mapped to GPU to prevent offloading bottlenecks.
* **Interactive Web UI:** Built with **Gradio** supporting both microphone audio input and text queries.

---

## 🛠️ Tech Stack

* **Orchestration:** LangGraph, LangChain
* **LLM & Quantization:** Qwen2.5-3B-Instruct, BitsAndBytes (4-bit NF4)
* **Vector Store & Search:** Qdrant, Rank-BM25, Sentence-Transformers (`all-MiniLM-L6-v2`)
* **Voice & Audio:** OpenAI Whisper, gTTS (Google Text-to-Speech)
* **Interface & Deployment:** Gradio, Docker, Python 3.10+

---

## 📂 Project Structure

```tree
enterprise-voice-agentic-rag/
├── src/
│   ├── rag/
│   │   ├── hybrid_retriever.py   # BM25 + Qdrant hybrid search engine
│   │   └── agentic_graph.py      # LangGraph state machine & local LLM wrapper
│   ├── audio/
│   │   └── voice_pipeline.py     # Whisper STT & gTTS audio processing
│   └── ui/
│       └── app.py                # Gradio web application interface
├── data/
│   └── enterprise_policy.txt     # Enterprise knowledge base corpus
├── Dockerfile                    # Production container configuration
├── requirements.txt              # Pinned project dependencies
└── README.md
