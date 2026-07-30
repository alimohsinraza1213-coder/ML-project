"""
schemas.py - Pydantic Data Models

All request/response schemas used by the FastAPI endpoints and
internal data exchange between modules.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
import uuid


# ─── Citation & Source ───────────────────────────────────────────────────────

class Citation(BaseModel):
    title: str = Field(..., description="Page / article title")
    url: str = Field(..., description="Source URL")
    snippet: str = Field(default="", description="Relevant excerpt")
    domain: str = Field(default="", description="Root domain")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Confidence 0-1")
    verified: bool = Field(default=False, description="Cross-verified with another source")


# ─── Tool Call ────────────────────────────────────────────────────────────────

class ToolCall(BaseModel):
    tool_name: str
    tool_input: Dict[str, Any] = Field(default_factory=dict)
    tool_output: Optional[str] = None
    execution_time_ms: Optional[float] = None
    success: bool = True
    error: Optional[str] = None


# ─── Chat ────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10000)
    conversation_id: Optional[str] = Field(default=None)
    user_id: str = Field(default="default-user-id")
    enable_search: bool = Field(default=True)
    enable_memory: bool = Field(default=True)
    stream: bool = Field(default=False)


class ChatResponse(BaseModel):
    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    conversation_id: str
    content: str
    role: str = "assistant"
    tool_calls: List[ToolCall] = Field(default_factory=list)
    citations: List[Citation] = Field(default_factory=list)
    memories_used: List[str] = Field(default_factory=list)
    confidence_score: float = Field(default=1.0)
    reasoning_steps: List[str] = Field(default_factory=list)
    tokens_used: int = Field(default=0)
    search_performed: bool = Field(default=False)
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ─── Memory ──────────────────────────────────────────────────────────────────

class MemoryCreate(BaseModel):
    content: str = Field(..., min_length=1)
    memory_type: str = Field(default="general")
    importance_score: float = Field(default=0.5, ge=0.0, le=1.0)
    user_id: str = Field(default="default-user-id")


class MemoryRead(BaseModel):
    id: str
    content: str
    memory_type: str
    importance_score: float
    created_at: datetime
    last_accessed: Optional[datetime]
    access_count: int

    class Config:
        from_attributes = True


class MemorySearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    user_id: str = Field(default="default-user-id")
    top_k: int = Field(default=5, ge=1, le=20)
    memory_type: Optional[str] = None


class MemorySearchResult(BaseModel):
    memories: List[MemoryRead]
    query: str
    total_found: int


# ─── Conversation ────────────────────────────────────────────────────────────

class ConversationCreate(BaseModel):
    user_id: str = Field(default="default-user-id")
    title: Optional[str] = None


class ConversationRead(BaseModel):
    id: str
    user_id: str
    title: Optional[str]
    created_at: datetime
    updated_at: Optional[datetime]
    message_count: int = 0

    class Config:
        from_attributes = True


class MessageRead(BaseModel):
    id: str
    conversation_id: str
    role: str
    content: str
    citations: Optional[List[Citation]] = None
    tool_calls: Optional[List[ToolCall]] = None
    confidence_score: Optional[float] = None
    created_at: datetime

    class Config:
        from_attributes = True


# ─── Search ──────────────────────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    max_results: int = Field(default=5, ge=1, le=10)
    user_id: str = Field(default="default-user-id")


class SearchResult(BaseModel):
    query: str
    results: List[Citation]
    total_results: int
    search_time_ms: float


# ─── Health / Status ─────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    openai_configured: bool
    tavily_configured: bool
    database_ok: bool
    chromadb_ok: bool
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ─── Agent State (LangGraph internal) ────────────────────────────────────────

class AgentState(BaseModel):
    """Internal state object passed between LangGraph nodes."""
    # Input
    user_message: str
    user_id: str = "default-user-id"
    conversation_id: str = ""
    enable_search: bool = True
    enable_memory: bool = True

    # Working state
    intent: str = ""
    needs_search: bool = False
    needs_tool: bool = False
    tool_name: Optional[str] = None
    tool_input: Dict[str, Any] = Field(default_factory=dict)

    # Retrieved data
    retrieved_memories: List[str] = Field(default_factory=list)
    search_results: List[Dict[str, Any]] = Field(default_factory=list)
    tool_results: List[ToolCall] = Field(default_factory=list)

    # Output
    reasoning_steps: List[str] = Field(default_factory=list)
    final_answer: str = ""
    citations: List[Citation] = Field(default_factory=list)
    confidence_score: float = 1.0
    tokens_used: int = 0

    # History
    conversation_history: List[Dict[str, str]] = Field(default_factory=list)

    class Config:
        arbitrary_types_allowed = True


# ─── Settings ────────────────────────────────────────────────────────────────

class UserSettingsUpdate(BaseModel):
    preferred_model: Optional[str] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    enable_memory: Optional[bool] = None
    enable_search: Optional[bool] = None
    enable_citations: Optional[bool] = None
    max_search_results: Optional[int] = Field(default=None, ge=1, le=10)
    theme: Optional[str] = None
    language: Optional[str] = None


class UserSettingsRead(BaseModel):
    preferred_model: str
    temperature: float
    enable_memory: bool
    enable_search: bool
    enable_citations: bool
    max_search_results: int
    theme: str
    language: str

    class Config:
        from_attributes = True
