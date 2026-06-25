from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    message: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    document_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=10)


class RetrievedChunk(BaseModel):
    document_id: str
    chunk_id: str
    chunk_index: int
    source: str
    content: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    cached: bool
    chunks: list[RetrievedChunk]


class HealthResponse(BaseModel):
    status: str
    app: str
