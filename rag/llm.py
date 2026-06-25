import httpx

from rag.reranking import CandidateChunk


class LLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature

    async def answer(self, question: str, chunks: list[CandidateChunk]) -> str:
        if not self.api_key or self.api_key == "replace-me":
            return self._extractive_answer(question, chunks)

        context = "\n\n".join(
            f"[{idx}] Source: {chunk.source}, chunk {chunk.chunk_index}\n{chunk.content}"
            for idx, chunk in enumerate(chunks, start=1)
        )
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a professional RAG assistant. Answer only from the provided "
                        "context. If the context is insufficient, say what is missing. Cite "
                        "the source chunk numbers used."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}

        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()

        return data["choices"][0]["message"]["content"].strip()

    @staticmethod
    def _extractive_answer(question: str, chunks: list[CandidateChunk]) -> str:
        if not chunks:
            return "I could not find relevant context to answer the question."

        sources = ", ".join(
            f"{chunk.source} chunk {chunk.chunk_index}" for chunk in chunks[:3]
        )
        return (
            "Model API is not configured, so this is an extractive answer from the "
            f"highest-ranked chunks for: {question}\n\n"
            f"{chunks[0].content}\n\nSources: {sources}"
        )
