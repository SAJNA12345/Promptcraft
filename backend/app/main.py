"""FastAPI application entry point for PromptCraft."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.database import Base, engine
from app.models import User  # noqa: F401 - ensure ORM tables are registered
from app.routers import auth, llm

settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize database schema on startup."""
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="PromptCraft API",
    description=(
        "Intelligent Prompt Assistant automating the user-centered LLM prompting "
        "taxonomy from 'How to Ask the AI: A User Perspective Survey for LLM Prompting'."
    ),
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(llm.router)


@app.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    """Basic liveness endpoint."""
    return {"status": "ok", "app": settings.app_name, "phase": "1"}
