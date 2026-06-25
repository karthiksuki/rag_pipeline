from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection
from sentence_transformers import SentenceTransformer

from rag.chunking import Chunk
from rag.reranking import CandidateChunk


class ChromaVectorStore:
    def __init__(
        self,
        persist_path: Path,
        embedding_model_name: str,
        collection_name: str = "documents",
    ) -> None:
        self.client = chromadb.PersistentClient(path=str(persist_path))
        self.collection: Collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.embedding_model = SentenceTransformer(embedding_model_name)

    def add_document(
        self,
        document_id: str,
        filename: str,
        chunks: list[Chunk],
    ) -> None:
        if not chunks:
            return

        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedding_model.encode(texts, normalize_embeddings=True).tolist()
        ids = [f"{document_id}:{chunk.index}" for chunk in chunks]
        metadatas = [
            {
                "document_id": document_id,
                "chunk_index": chunk.index,
                "source": filename,
            }
            for chunk in chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def query(
        self,
        question: str,
        candidate_count: int,
        document_id: str | None = None,
    ) -> list[CandidateChunk]:
        query_embedding = self.embedding_model.encode(
            [question],
            normalize_embeddings=True,
        ).tolist()
        where = {"document_id": document_id} if document_id else None
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=candidate_count,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        candidates: list[CandidateChunk] = []
        for chunk_id, content, metadata, distance in zip(
            ids,
            documents,
            metadatas,
            distances,
            strict=False,
        ):
            candidates.append(
                CandidateChunk(
                    document_id=str(metadata.get("document_id", "")),
                    chunk_id=str(chunk_id),
                    chunk_index=int(metadata.get("chunk_index", 0)),
                    source=str(metadata.get("source", "")),
                    content=str(content),
                    score=1 / (1 + float(distance)),
                )
            )

        return candidates
