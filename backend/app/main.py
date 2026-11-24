"""FastAPI app for the ShikshaTrace Socratic CBSE Class 10 Math Companion.

Run from repo root: uvicorn backend.app.main:app --reload --port 8000
"""
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import get_settings
from backend.app.pipeline import OrchestrationPipeline
from backend.app.routers import auth, evaluate, student


def create_app() -> FastAPI:
    app = FastAPI(
        title="ShikshaTrace Socratic Companion Backend",
        version="0.1.0",
        description="FastAPI orchestration backend serving Socratic tutoring instructions, knowledge tracing, and state analytics.",
    )

    # Configure CORS for frontend dashboard and developer tools
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Initialize orchestration pipeline with dynamic configuration
    app.state.pipeline = OrchestrationPipeline(get_settings())

    # Register routers for auth, evaluation, and student profiles
    app.include_router(auth.router)
    app.include_router(evaluate.router)
    app.include_router(student.router)

    @app.post("/mcp", tags=["mcp"])
    async def mcp_handler(request: Request) -> dict:
        """JSON-RPC 2.0 endpoint for MCP-compatible ChatGPT plugins and agents."""
        from backend.app.mcp_server import ShikshaTraceMCPServer

        body = await request.json()
        server = ShikshaTraceMCPServer(request.app.state.pipeline)
        result = server.handle_request(body)
        return result or {}

    @app.get("/health", tags=["health"])
    def health() -> dict:
        """Health check endpoint for container probes and uptime monitoring."""
        return {"status": "ok"}

    return app


app = create_app()
