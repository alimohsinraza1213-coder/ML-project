"""
memory_tool.py - Memory Retrieval Tool

Wraps the MemoryManager for use as an agent tool, enabling the AI
to explicitly query long-term memory during a conversation turn.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

from loguru import logger

from backend.memory.memory_manager import memory_manager
from backend.models.schemas import MemoryRead


async def retrieve_memories(
    query: str,
    user_id: str = "default-user-id",
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Search long-term memory for information relevant to the query.

    Args:
        query: Natural language query to search memories
        user_id: ID of the user whose memories to search
        top_k: Maximum number of memories to return

    Returns:
        Dict with memories list and summary string
    """
    try:
        memories: List[MemoryRead] = await memory_manager.search_memories(
            query=query,
            user_id=user_id,
            top_k=top_k,
        )

        if not memories:
            return {
                "query": query,
                "memories": [],
                "summary": "No relevant memories found.",
                "count": 0,
                "error": None,
            }

        memory_texts = []
        for i, mem in enumerate(memories, 1):
            memory_texts.append(
                f"{i}. [{mem.memory_type.upper()}] {mem.content} "
                f"(importance: {mem.importance_score:.1f})"
            )

        return {
            "query": query,
            "memories": [m.model_dump() for m in memories],
            "summary": "\n".join(memory_texts),
            "count": len(memories),
            "error": None,
        }

    except Exception as e:
        logger.error(f"Memory retrieval error: {e}")
        return {
            "query": query,
            "memories": [],
            "summary": f"Memory retrieval failed: {e}",
            "count": 0,
            "error": str(e),
        }


async def store_memory_tool(
    content: str,
    user_id: str = "default-user-id",
    memory_type: str = "general",
    importance_score: float = 0.7,
) -> Dict[str, Any]:
    """
    Explicitly store a memory from agent context.

    Args:
        content: The information to remember
        user_id: User ID
        memory_type: 'general' | 'preference' | 'fact' | 'context'
        importance_score: 0.0 – 1.0

    Returns:
        Confirmation dict
    """
    from backend.models.schemas import MemoryCreate

    try:
        result = await memory_manager.store_memory(
            MemoryCreate(
                content=content,
                memory_type=memory_type,
                importance_score=importance_score,
                user_id=user_id,
            )
        )
        return {
            "success": True,
            "memory_id": result.id,
            "message": f"Stored memory: {content[:80]}...",
            "error": None,
        }
    except Exception as e:
        logger.error(f"Store memory tool error: {e}")
        return {
            "success": False,
            "memory_id": None,
            "message": f"Failed to store memory: {e}",
            "error": str(e),
        }


def format_memories_result(data: Dict[str, Any]) -> str:
    """Format memory results as readable markdown."""
    if data.get("error"):
        return f"❌ Memory error: {data['error']}"
    if data["count"] == 0:
        return f"🧠 No memories found for: *{data['query']}*"
    return (
        f"🧠 **Memories relevant to:** *{data['query']}*\n\n"
        + data["summary"]
    )
