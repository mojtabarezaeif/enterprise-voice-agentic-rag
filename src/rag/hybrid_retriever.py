import os
import torch
from typing import List
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document


class HybridRetrieverEngine:
    """
    Combines dense vector search (Qdrant + BGE-M3) and sparse keyword search (BM25)
    using Reciprocal Rank Fusion (RRF) for bilingual (English/Persian) retrieval.
    """

    def __init__(self, docs_dir: str = "data/sample_docs", embedding_model: str = "BAAI/bge-m3"):
        self.docs_dir = docs_dir
        self.embedding_model_name = embedding_model
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.vectorstore = None
        self.bm25 = None
        self.chunks: List[Document] = []

    def _load_and_split_documents(self) -> List[Document]:
        documents = []
        for filename in os.listdir(self.docs_dir):
            filepath = os.path.join(self.docs_dir, filename)
            if filename.endswith(".txt") or filename.endswith(".md"):
                loader = TextLoader(filepath, encoding="utf-8")
                documents.extend(loader.load())
            elif filename.endswith(".pdf"):
                loader = PyPDFLoader(filepath)
                documents.extend(loader.load())

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=80,
            separators=["\n## ", "\n\n", "\n", ".", " "],
        )
        return text_splitter.split_documents(documents)

    def build_index(self):
        self.chunks = self._load_and_split_documents()
        if not self.chunks:
            raise ValueError(f"No documents found in {self.docs_dir}")

        # 1. Dense Vector Retriever (In-memory Qdrant)
        client = QdrantClient(":memory:")
        client.create_collection(
            collection_name="enterprise_knowledge",
            vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
        )
        self.vectorstore = QdrantVectorStore(
            client=client,
            collection_name="enterprise_knowledge",
            embedding=self.embeddings,
        )
        self.vectorstore.add_documents(self.chunks)

        # 2. Sparse Keyword Retriever (BM25)
        tokenized_corpus = [doc.page_content.lower().split() for doc in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        print(f"Hybrid index built successfully with {len(self.chunks)} chunks.")

    def retrieve(self, query: str, top_k: int = 3) -> List[Document]:
        if self.vectorstore is None or self.bm25 is None:
            self.build_index()

        # Dense retrieval
        dense_docs = self.vectorstore.similarity_search(query, k=top_k)

        # Sparse BM25 retrieval
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        top_bm25_indices = sorted(
            range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
        )[:top_k]
        sparse_docs = [self.chunks[i] for i in top_bm25_indices]

        # Reciprocal Rank Fusion (RRF) deduplication & ranking
        rrf_scores = {}
        doc_map = {}
        k_rrf = 60

        for rank, doc in enumerate(dense_docs):
            content = doc.page_content
            doc_map[content] = doc
            rrf_scores[content] = rrf_scores.get(content, 0.0) + 0.6 / (k_rrf + rank + 1)

        for rank, doc in enumerate(sparse_docs):
            content = doc.page_content
            doc_map[content] = doc
            rrf_scores[content] = rrf_scores.get(content, 0.0) + 0.4 / (k_rrf + rank + 1)

        sorted_contents = sorted(rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True)
        return [doc_map[c] for c in sorted_contents[:top_k]]
