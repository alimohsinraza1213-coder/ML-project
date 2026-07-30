"""
main.py - FastAPI Application Entry Point

Registers all API routes, middleware, startup/shutdown events,
and provides a comprehensive REST API for the AI assistant.

Endpoints:
  POST /api/chat              – Send a message to the agent
  GET  /api/conversations     – List conversations
  GET  /api/conversations/{id}/messages – Get messages
  POST /api/memory            – Store a memory
  GET  /api/memory            – List memories
  POST /api/memory/search     – Search memories
  DELETE /api/memory/{id}     – Delete a memory
  POST /api/search            – Direct web search
  GET  /api/settings          – Get user settings
  PUT  /api/settings          – Update user settings
  GET  /api/health            – Health check
"""

import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Optional

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.assistant_agent import assistant_agent
from backend.config import settings
from backend.database import (
    AppLog,
    Conversation,
    Message,
    User,
    UserSettings,
    get_db,
    init_db,
)
from backend.memory.memory_manager import memory_manager
from backend.models.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationRead,
    HealthResponse,
    MemoryCreate,
    MemoryRead,
    MemorySearchRequest,
    MessageRead,
    SearchRequest,
    SearchResult,
    UserSettingsRead,
    UserSettingsUpdate,
)
from backend.tools.search_tool import web_search


# ─── Logging Setup ────────────────────────────────────────────────────────────

os.makedirs("logs", exist_ok=True)
logger.remove()
logger.add(sys.stderr, level=settings.log_level, colorize=True, format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
logger.add(settings.log_file, rotation="10 MB", retention="7 days", level=settings.log_level)

# Suppress noisy uvicorn access logs in production
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


# ─── Lifespan ────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize resources on startup, clean up on shutdown."""
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    await init_db()
    logger.info("✅ Database initialized")
    logger.info(f"✅ OpenAI: {'configured' if settings.has_openai_key else 'NOT configured'}")
    logger.info(f"✅ Tavily: {'configured' if settings.has_tavily_key else 'NOT configured (mock mode)'}")
    logger.info(f"✅ Weather: {'configured' if settings.has_weather_key else 'NOT configured (mock mode)'}")
    yield
    logger.info("Shutting down AI Assistant...")


# ─── App Factory ─────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Intelligent Agent-Based AI Assistant with Real-Time Web Search, Tool Calling, Long-Term Memory, and Source Verification",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Exception Handlers ───────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"},
    )


# ─── Health ───────────────────────────────────────────────────────────────────

@app.get("/api/health", response_model=HealthResponse, tags=["System"])
async def health_check(db: AsyncSession = Depends(get_db)):
    """Check if all system components are operational."""
    db_ok = False
    try:
        await db.execute(select(func.now()))
        db_ok = True
    except Exception:
        pass

    chroma_ok = memory_manager.health_check()

    return HealthResponse(
        status="ok" if (db_ok and settings.has_openai_key) else "degraded",
        version=settings.app_version,
        openai_configured=settings.has_openai_key,
        tavily_configured=settings.has_tavily_key,
        database_ok=db_ok,
        chromadb_ok=chroma_ok,
    )


# ─── Chat ─────────────────────────────────────────────────────────────────────

@app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest):
    """
    Send a message to the AI assistant.

    The agent will automatically:
    - Analyse intent
    - Retrieve relevant memories
    - Search the web if needed
    - Call appropriate tools
    - Verify sources
    - Return a cited, confident response
    """
    if not settings.has_openai_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OPENAI_API_KEY is not configured. Please add it to your .env file.",
        )
    try:
        response = await assistant_agent.chat(request)
        return response
    except Exception as e:
        logger.error(f"Chat endpoint error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ─── Conversations ────────────────────────────────────────────────────────────

@app.get("/api/conversations", response_model=List[ConversationRead], tags=["Conversations"])
async def list_conversations(
    user_id: str = Query(default="default-user-id"),
    limit: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    """List all conversations for a user."""
    result = await db.execute(
        select(Conversation)
        .where(Conversation.user_id == user_id, Conversation.is_active == True)
        .order_by(Conversation.updated_at.desc())
        .limit(limit)
    )
    conversations = result.scalars().all()
    output = []
    for conv in conversations:
        count_result = await db.execute(
            select(func.count(Message.id)).where(Message.conversation_id == conv.id)
        )
        msg_count = count_result.scalar() or 0
        output.append(ConversationRead(
            id=conv.id,
            user_id=conv.user_id,
            title=conv.title,
            created_at=conv.created_at,
            updated_at=conv.updated_at,
            message_count=msg_count,
        ))
    return output


@app.get("/api/conversations/{conversation_id}/messages", response_model=List[MessageRead], tags=["Conversations"])
async def get_messages(
    conversation_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
):
    """Retrieve messages for a conversation."""
    result = await db.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc())
        .limit(limit)
    )
    messages = result.scalars().all()
    output = []
    for m in messages:
        citations = None
        tool_calls = None
        try:
            if m.citations:
                citations = json.loads(m.citations)
        except Exception:
            pass
        try:
            if m.tool_calls:
                tool_calls = json.loads(m.tool_calls)
        except Exception:
            pass
        output.append(MessageRead(
            id=m.id,
            conversation_id=m.conversation_id,
            role=m.role,
            content=m.content,
            citations=citations,
            tool_calls=tool_calls,
            confidence_score=m.confidence_score,
            created_at=m.created_at,
        ))
    return output


@app.delete("/api/conversations/{conversation_id}", tags=["Conversations"])
async def delete_conversation(
    conversation_id: str,
    user_id: str = Query(default="default-user-id"),
    db: AsyncSession = Depends(get_db),
):
    """Soft-delete a conversation."""
    result = await db.execute(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
    )
    conv = result.scalar_one_or_none()
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    conv.is_active = False
    await db.commit()
    return {"detail": "Conversation deleted"}


# ─── Memory ───────────────────────────────────────────────────────────────────

@app.post("/api/memory", response_model=MemoryRead, tags=["Memory"])
async def create_memory(memory: MemoryCreate):
    """Explicitly store a long-term memory."""
    return await memory_manager.store_memory(memory)


@app.get("/api/memory", response_model=List[MemoryRead], tags=["Memory"])
async def list_memories(
    user_id: str = Query(default="default-user-id"),
    limit: int = Query(default=50, ge=1, le=200),
):
    """List all stored memories for a user."""
    return await memory_manager.get_all_memories(user_id=user_id, limit=limit)


@app.post("/api/memory/search", response_model=List[MemoryRead], tags=["Memory"])
async def search_memories(request: MemorySearchRequest):
    """Semantic search over stored memories."""
    return await memory_manager.search_memories(
        query=request.query,
        user_id=request.user_id,
        top_k=request.top_k,
        memory_type=request.memory_type,
    )


@app.delete("/api/memory/{memory_id}", tags=["Memory"])
async def delete_memory(
    memory_id: str,
    user_id: str = Query(default="default-user-id"),
):
    """Delete a specific memory."""
    deleted = await memory_manager.delete_memory(memory_id=memory_id, user_id=user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"detail": "Memory deleted"}


# ─── Web Search ───────────────────────────────────────────────────────────────

@app.post("/api/search", response_model=SearchResult, tags=["Search"])
async def search(request: SearchRequest):
    """Perform a direct real-time web search."""
    import time
    data = await web_search(query=request.query, max_results=request.max_results)
    return SearchResult(
        query=data["query"],
        results=data.get("results", []),
        total_results=data.get("total_results", 0),
        search_time_ms=data.get("search_time_ms", 0.0),
    )


# ─── Settings ────────────────────────────────────────────────────────────────

@app.get("/api/settings", response_model=UserSettingsRead, tags=["Settings"])
async def get_settings_endpoint(
    user_id: str = Query(default="default-user-id"),
    db: AsyncSession = Depends(get_db),
):
    """Get user settings."""
    result = await db.execute(
        select(UserSettings).where(UserSettings.user_id == user_id)
    )
    s = result.scalar_one_or_none()
    if not s:
        raise HTTPException(status_code=404, detail="Settings not found")
    return UserSettingsRead(
        preferred_model=s.preferred_model,
        temperature=s.temperature,
        enable_memory=s.enable_memory,
        enable_search=s.enable_search,
        enable_citations=s.enable_citations,
        max_search_results=s.max_search_results,
        theme=s.theme,
        language=s.language,
    )


@app.put("/api/settings", response_model=UserSettingsRead, tags=["Settings"])
async def update_settings(
    update: UserSettingsUpdate,
    user_id: str = Query(default="default-user-id"),
    db: AsyncSession = Depends(get_db),
):
    """Update user settings."""
    result = await db.execute(
        select(UserSettings).where(UserSettings.user_id == user_id)
    )
    s = result.scalar_one_or_none()
    if not s:
        raise HTTPException(status_code=404, detail="Settings not found")
    for field, value in update.model_dump(exclude_none=True).items():
        setattr(s, field, value)
    await db.commit()
    await db.refresh(s)
    return UserSettingsRead(
        preferred_model=s.preferred_model,
        temperature=s.temperature,
        enable_memory=s.enable_memory,
        enable_search=s.enable_search,
        enable_citations=s.enable_citations,
        max_search_results=s.max_search_results,
        theme=s.theme,
        language=s.language,
    )


# ─── Dev Server ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "backend.main:app",
        host=settings.backend_host,
        port=settings.backend_port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )
