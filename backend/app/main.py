"""FastAPI app. Run from the repo root: uvicorn backend.app.main:app --reload --port 8000"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import get_settings
from backend.app.pipeline import Pipeline
from backend.app.routers import evaluate, student


def create_app() -> FastAPI:
    app = FastAPI(title="ShikshaTrace API", version="0.1.0")
    # Open CORS so the React dashboard (Vite dev server) can call the API directly.
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.state.pipeline = Pipeline(get_settings())
    app.include_router(evaluate.router)
    app.include_router(student.router)

    @app.get("/health", tags=["health"])
    def health() -> dict:
        return {"status": "ok"}

    return app


app = create_app()
