from functools import lru_cache

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from rag.cache import AnswerCache
from rag.chunking import SemanticChunker
from rag.config import Settings, get_settings
from rag.llm import LLMClient
from rag.models import HealthResponse, QueryRequest, QueryResponse, UploadResponse
from rag.reranking import Reranker
from rag.service import RagService
from rag.vector_store import ChromaVectorStore


settings = get_settings()
app = FastAPI(title=settings.app_name, version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache
def get_rag_service() -> RagService:
    current_settings: Settings = get_settings()
    return RagService(
        upload_dir=current_settings.upload_dir,
        chunker=SemanticChunker(
            model_name=current_settings.embedding_model,
            overlap_ratio=current_settings.chunk_overlap_ratio,
        ),
        vector_store=ChromaVectorStore(
            persist_path=current_settings.chroma_path,
            embedding_model_name=current_settings.embedding_model,
        ),
        reranker=Reranker(current_settings.reranker_model),
        llm=LLMClient(
            base_url=current_settings.llm_base_url,
            api_key=current_settings.llm_api_key,
            model=current_settings.llm_model,
            temperature=current_settings.llm_temperature,
        ),
        cache=AnswerCache(
            redis_url=current_settings.redis_url,
            sqlite_path=current_settings.cache_sqlite_path,
            ttl_seconds=current_settings.cache_ttl_seconds,
        ),
        retrieval_candidates=current_settings.retrieval_candidates,
        rerank_top_k=current_settings.rerank_top_k,
    )


@app.get("/", response_model=HealthResponse)
async def root() -> HealthResponse:
    return HealthResponse(status="ok", app=settings.app_name)


@app.get(f"{settings.api_prefix}/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", app=settings.app_name)


@app.post(f"{settings.api_prefix}/documents/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    service: RagService = Depends(get_rag_service),
) -> UploadResponse:
    try:
        return await service.ingest_upload(file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post(f"{settings.api_prefix}/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    service: RagService = Depends(get_rag_service),
) -> QueryResponse:
    try:
        return await service.answer_question(
            question=request.question,
            document_id=request.document_id,
            top_k=request.top_k,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
