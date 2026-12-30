"""FastAPI app. Everything is under /api (nginx / Vite proxy)."""

from __future__ import annotations

import hmac
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from agentic_rag import __version__
from agentic_rag.config import Settings, get_settings
from agentic_rag.errors import NotFoundError, RagError, ValidationError
from agentic_rag.factory import build_service
from agentic_rag.schemas import AskIn, AskOut, DocumentOut
from agentic_rag.service import RagService


def create_app(settings: Settings | None = None, service: RagService | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or build_service(settings)
        yield

    app = FastAPI(title="Agentic RAG with Self-Correction", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["X-API-Key", "Content-Type"],
    )

    @app.exception_handler(RagError)
    async def _err(_: Request, exc: RagError) -> JSONResponse:
        code = {NotFoundError: 404, ValidationError: 422}.get(type(exc), 400)
        return JSONResponse({"detail": str(exc)}, status_code=code)

    def svc(request: Request) -> RagService:
        return request.app.state.service

    def auth(x_api_key: str | None = Header(default=None)) -> None:
        if settings.api_key is None:
            return
        if not x_api_key or not hmac.compare_digest(x_api_key, settings.api_key.get_secret_value()):
            raise HTTPException(401, "Invalid or missing API key")

    @app.get("/health")
    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    api = APIRouter(prefix="/api", dependencies=[Depends(auth)])

    @api.get("/config")
    def config() -> dict:
        return {
            "auth_required": settings.api_key is not None,
            "retrieval_k": settings.retrieval_k,
            "rerank_top_n": settings.rerank_top_n,
            "reranker": settings.reranker,
            "max_rewrites": settings.max_rewrites,
            "max_regenerations": settings.max_regenerations,
            "max_upload_mb": settings.max_upload_mb,
        }

    @api.post("/ask", response_model=AskOut)
    async def ask(body: AskIn, s: RagService = Depends(svc)):
        return await run_in_threadpool(s.ask, body.question)

    @api.get("/history", response_model=list[AskOut])
    def history(limit: int = 50, s: RagService = Depends(svc)):
        return s.history(max(1, min(limit, 200)))

    @api.get("/history/{qid}", response_model=AskOut)
    def history_item(qid: int, s: RagService = Depends(svc)):
        return s.get_query(qid)

    @api.get("/documents", response_model=list[DocumentOut])
    def documents(s: RagService = Depends(svc)):
        return s.list_documents()

    @api.post("/documents", response_model=DocumentOut, status_code=201)
    async def upload(file: UploadFile = File(...), s: RagService = Depends(svc)):
        limit = settings.max_upload_mb * 1024 * 1024
        data = await file.read(limit + 1)
        return await run_in_threadpool(s.add_document, file.filename or "upload.txt", data)

    @api.delete("/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: int, s: RagService = Depends(svc)):
        s.delete_document(doc_id)

    app.include_router(api)
    return app


def app_factory() -> FastAPI:  # for `uvicorn agentic_rag.api.app:app_factory --factory`
    return create_app()
