"""
memory_manager.py - Long-Term Memory System

Manages semantic memory storage and retrieval using ChromaDB for vector
similarity search and SQLite for structured metadata.

Features:
  - Store memories with embeddings
  - Semantic similarity search
  - Importance-based retrieval
  - Memory deduplication
  - Access tracking
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import List, Optional, Dict, Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from loguru import logger
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import settings
from backend.database import Memory, AsyncSessionLocal
from backend.models.schemas import MemoryCreate, MemoryRead


class MemoryManager:
    """
    Dual-store memory: ChromaDB for semantic search, SQLite for metadata.
    """

    def __init__(self) -> None:
        self._chroma_client: Optional[chromadb.PersistentClient] = None
        self._collection = None
        self._initialized = False

    def _get_client(self) -> chromadb.PersistentClient:
        if self._chroma_client is None:
            self._chroma_client = chromadb.PersistentClient(
                path=settings.chroma_persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        return self._chroma_client

    def _get_collection(self):
        if self._collection is None:
            client = self._get_client()
            self._collection = client.get_or_create_collection(
                name=settings.chroma_collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    # ── Store ────────────────────────────────────────────────────────────────

    async def store_memory(self, memory_create: MemoryCreate) -> MemoryRead:
        """Store a new memory in both ChromaDB and SQLite."""
        memory_id = str(uuid.uuid4())
        chroma_id = f"mem_{memory_id}"

        # 1. Store in ChromaDB (handles embedding automatically)
        try:
            collection = self._get_collection()
            collection.add(
                ids=[chroma_id],
                documents=[memory_create.content],
                metadatas=[{
                    "user_id": memory_create.user_id,
                    "memory_type": memory_create.memory_type,
                    "importance_score": memory_create.importance_score,
                    "created_at": datetime.utcnow().isoformat(),
                }],
            )
        except Exception as e:
            logger.error(f"ChromaDB store error: {e}")
            chroma_id = None

        # 2. Store metadata in SQLite
        async with AsyncSessionLocal() as session:
            memory = Memory(
                id=memory_id,
                user_id=memory_create.user_id,
                content=memory_create.content,
                memory_type=memory_create.memory_type,
                importance_score=memory_create.importance_score,
                chroma_id=chroma_id,
            )
            session.add(memory)
            await session.commit()
            await session.refresh(memory)

        logger.info(f"Stored memory {memory_id} for user {memory_create.user_id}")
        return MemoryRead(
            id=memory.id,
            content=memory.content,
            memory_type=memory.memory_type,
            importance_score=memory.importance_score,
            created_at=memory.created_at,
            last_accessed=memory.last_accessed,
            access_count=memory.access_count,
        )

    # ── Retrieve ─────────────────────────────────────────────────────────────

    async def search_memories(
        self,
        query: str,
        user_id: str,
        top_k: int = 5,
        memory_type: Optional[str] = None,
    ) -> List[MemoryRead]:
        """Semantic search over stored memories."""
        results: List[MemoryRead] = []

        try:
            collection = self._get_collection()
            where_filter: Dict[str, Any] = {"user_id": user_id}
            if memory_type:
                where_filter["memory_type"] = memory_type

            chroma_results = collection.query(
                query_texts=[query],
                n_results=min(top_k, max(collection.count(), 1)),
                where=where_filter if collection.count() > 0 else None,
            )

            ids = chroma_results.get("ids", [[]])[0]
            if not ids:
                return []

            # Map chroma_ids → SQLite records
            async with AsyncSessionLocal() as session:
                for chroma_id in ids:
                    sql_result = await session.execute(
                        select(Memory).where(Memory.chroma_id == chroma_id)
                    )
                    memory = sql_result.scalar_one_or_none()
                    if memory:
                        results.append(MemoryRead(
                            id=memory.id,
                            content=memory.content,
                            memory_type=memory.memory_type,
                            importance_score=memory.importance_score,
                            created_at=memory.created_at,
                            last_accessed=memory.last_accessed,
                            access_count=memory.access_count,
                        ))
                        # Update access stats
                        await session.execute(
                            update(Memory)
                            .where(Memory.id == memory.id)
                            .values(
                                last_accessed=datetime.utcnow(),
                                access_count=memory.access_count + 1,
                            )
                        )
                await session.commit()

        except Exception as e:
            logger.error(f"Memory search error: {e}")

        return results

    async def get_all_memories(
        self, user_id: str, limit: int = 50
    ) -> List[MemoryRead]:
        """Retrieve all memories for a user ordered by importance."""
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(Memory)
                .where(Memory.user_id == user_id)
                .order_by(Memory.importance_score.desc())
                .limit(limit)
            )
            memories = result.scalars().all()
            return [
                MemoryRead(
                    id=m.id,
                    content=m.content,
                    memory_type=m.memory_type,
                    importance_score=m.importance_score,
                    created_at=m.created_at,
                    last_accessed=m.last_accessed,
                    access_count=m.access_count,
                )
                for m in memories
            ]

    async def delete_memory(self, memory_id: str, user_id: str) -> bool:
        """Delete a memory by ID."""
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(Memory).where(
                    Memory.id == memory_id, Memory.user_id == user_id
                )
            )
            memory = result.scalar_one_or_none()
            if not memory:
                return False

            # Remove from ChromaDB
            if memory.chroma_id:
                try:
                    collection = self._get_collection()
                    collection.delete(ids=[memory.chroma_id])
                except Exception as e:
                    logger.warning(f"ChromaDB delete error: {e}")

            await session.delete(memory)
            await session.commit()
            logger.info(f"Deleted memory {memory_id}")
            return True

    async def extract_and_store_from_conversation(
        self,
        user_message: str,
        assistant_message: str,
        user_id: str,
    ) -> None:
        """
        Heuristically extract memorable facts from a conversation turn
        and store them as long-term memories.
        """
        # Simple heuristics: look for personal facts, preferences, names
        triggers = [
            "my name is", "i am", "i'm", "i work", "i live", "i like",
            "i prefer", "i hate", "my favorite", "remember that", "don't forget",
            "i was born", "my email", "my phone",
        ]
        combined = user_message.lower()
        if any(t in combined for t in triggers):
            await self.store_memory(
                MemoryCreate(
                    content=f"User said: {user_message}",
                    memory_type="preference",
                    importance_score=0.8,
                    user_id=user_id,
                )
            )
            logger.debug("Auto-stored user preference memory.")

    def health_check(self) -> bool:
        """Return True if ChromaDB is reachable."""
        try:
            client = self._get_client()
            client.heartbeat()
            return True
        except Exception:
            return False


# Singleton
memory_manager = MemoryManager()
