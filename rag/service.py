from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile

from rag.cache import AnswerCache
from rag.chunking import SemanticChunker
from rag.document_loaders import extract_text
from rag.llm import LLMClient
from rag.models import QueryResponse, RetrievedChunk, UploadResponse
from rag.reranking import Reranker
from rag.vector_store import ChromaVectorStore


class RagService:
    def __init__(
        self,
        upload_dir: Path,
        chunker: SemanticChunker,
        vector_store: ChromaVectorStore,
        reranker: Reranker,
        llm: LLMClient,
        cache: AnswerCache,
        retrieval_candidates: int,
        rerank_top_k: int,
    ) -> None:
        self.upload_dir = upload_dir
        self.chunker = chunker
        self.vector_store = vector_store
        self.reranker = reranker
        self.llm = llm
        self.cache = cache
        self.retrieval_candidates = retrieval_candidates
        self.rerank_top_k = rerank_top_k

    async def ingest_upload(self, file: UploadFile) -> UploadResponse:
        document_id = str(uuid4())
        filename = Path(file.filename or "uploaded_document").name
        saved_path = self.upload_dir / f"{document_id}_{filename}"

        content = await file.read()
        if not content:
            raise ValueError("Uploaded file is empty.")
        saved_path.write_bytes(content)

        text = extract_text(saved_path, file.content_type)
        if not text.strip():
            raise ValueError("No readable text was found in the uploaded file.")

        chunks = self.chunker.split(text)
        if not chunks:
            raise ValueError("No chunks could be created from the uploaded file.")

        self.vector_store.add_document(document_id, filename, chunks)
        return UploadResponse(
            document_id=document_id,
            filename=filename,
            chunk_count=len(chunks),
            message="Document uploaded, semantically chunked, and indexed in ChromaDB.",
        )

    async def answer_question(
        self,
        question: str,
        document_id: str | None = None,
        top_k: int = 5,
    ) -> QueryResponse:
        top_k = min(top_k, self.rerank_top_k)
        cache_key = self.cache.make_key(question, document_id, top_k)
        cached = self.cache.get(cache_key)
        if cached:
            return QueryResponse(
                answer=cached["answer"],
                cached=True,
                chunks=[RetrievedChunk(**chunk) for chunk in cached["chunks"]],
            )

        candidates = self.vector_store.query(
            question,
            candidate_count=self.retrieval_candidates,
            document_id=document_id,
        )
        reranked = self.reranker.rerank(question, candidates, top_k=top_k)
        answer = await self.llm.answer(question, reranked)
        chunks = [
            RetrievedChunk(
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                chunk_index=chunk.chunk_index,
                source=chunk.source,
                content=chunk.content,
                score=chunk.score,
            )
            for chunk in reranked
        ]

        response = QueryResponse(answer=answer, cached=False, chunks=chunks)
        self.cache.set(
            cache_key,
            {
                "answer": response.answer,
                "chunks": [chunk.model_dump() for chunk in response.chunks],
            },
        )
        return response
