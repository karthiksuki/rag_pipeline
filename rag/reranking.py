from dataclasses import dataclass

from sentence_transformers import CrossEncoder


@dataclass(frozen=True)
class CandidateChunk:
    document_id: str
    chunk_id: str
    chunk_index: int
    source: str
    content: str
    score: float


class Reranker:
    """Reranks retrieval candidates and returns the strongest top-k evidence."""

    def __init__(self, model_name: str) -> None:
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        question: str,
        candidates: list[CandidateChunk],
        top_k: int = 5,
    ) -> list[CandidateChunk]:
        if not candidates:
            return []

        pairs = [(question, candidate.content) for candidate in candidates]
        scores = self.model.predict(pairs)
        reranked = [
            CandidateChunk(
                document_id=candidate.document_id,
                chunk_id=candidate.chunk_id,
                chunk_index=candidate.chunk_index,
                source=candidate.source,
                content=candidate.content,
                score=float(score),
            )
            for candidate, score in zip(candidates, scores, strict=False)
        ]
        return sorted(reranked, key=lambda item: item.score, reverse=True)[:top_k]
