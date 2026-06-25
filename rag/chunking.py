import re
from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class Chunk:
    content: str
    index: int


class SemanticChunker:
    """Sentence-aware chunker that splits on semantic shifts and keeps overlap."""

    def __init__(
        self,
        model_name: str,
        overlap_ratio: float = 0.20,
        breakpoint_percentile: int = 80,
        min_chunk_chars: int = 600,
        max_chunk_chars: int = 1_800,
    ) -> None:
        self.model = SentenceTransformer(model_name)
        self.overlap_ratio = overlap_ratio
        self.breakpoint_percentile = breakpoint_percentile
        self.min_chunk_chars = min_chunk_chars
        self.max_chunk_chars = max_chunk_chars

    def split(self, text: str) -> list[Chunk]:
        sentences = self._split_sentences(text)
        if not sentences:
            return []
        if len(sentences) == 1:
            return [Chunk(content=sentences[0], index=0)]

        embeddings = self.model.encode(sentences, normalize_embeddings=True)
        distances = 1 - np.sum(embeddings[:-1] * embeddings[1:], axis=1)
        threshold = float(np.percentile(distances, self.breakpoint_percentile))

        chunks: list[str] = []
        current: list[str] = []
        current_length = 0

        for idx, sentence in enumerate(sentences):
            sentence_length = len(sentence)
            should_break = False
            if idx > 0:
                semantic_shift = distances[idx - 1] >= threshold
                large_enough = current_length >= self.min_chunk_chars
                too_large = current_length + sentence_length > self.max_chunk_chars
                should_break = (semantic_shift and large_enough) or too_large

            if should_break and current:
                chunks.append(" ".join(current).strip())
                current = self._overlap_sentences(current)
                current_length = sum(len(item) for item in current)

            current.append(sentence)
            current_length += sentence_length

        if current:
            chunks.append(" ".join(current).strip())

        return [Chunk(content=chunk, index=index) for index, chunk in enumerate(chunks) if chunk]

    def _overlap_sentences(self, sentences: list[str]) -> list[str]:
        if not sentences:
            return []

        target_chars = max(1, int(sum(len(sentence) for sentence in sentences) * self.overlap_ratio))
        overlap: list[str] = []
        total_chars = 0

        for sentence in reversed(sentences):
            overlap.insert(0, sentence)
            total_chars += len(sentence)
            if total_chars >= target_chars:
                break

        return overlap

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        normalized = re.sub(r"\s+", " ", text).strip()
        if not normalized:
            return []
        return [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", normalized)
            if sentence.strip()
        ]
