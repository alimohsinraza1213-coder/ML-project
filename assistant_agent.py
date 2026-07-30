"""
assistant_agent.py - High-Level Assistant Agent

Provides the AssistantAgent class that orchestrates the LangGraph workflow,
manages conversation state, persists messages to the database, and
returns structured ChatResponse objects.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional

from loguru import logger
from sqlalchemy import select

from backend.config import settings
from backend.database import AsyncSessionLocal, Conversation, Message, User
from backend.models.schemas import ChatRequest, ChatResponse, Citation, ToolCall
from backend.workflows.langgraph_workflow import run_agent


class AssistantAgent:
    """
    Top-level agent that:
    1. Resolves / creates a Conversation record
    2. Loads conversation history from DB
    3. Runs the LangGraph workflow
    4. Persists the new messages
    5. Returns a ChatResponse
    """

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Process a user chat request end-to-end."""
        logger.info(f"AssistantAgent.chat | user={request.user_id} | msg='{request.message[:60]}'")

        # 1. Resolve conversation
        conversation_id = await self._resolve_conversation(
            request.user_id, request.conversation_id
        )

        # 2. Load history
        history = await self._load_history(conversation_id)

        # 3. Run the agentic workflow
        final_state = await run_agent(
            user_message=request.message,
            user_id=request.user_id,
            conversation_id=conversation_id,
            conversation_history=history,
            enable_search=request.enable_search,
            enable_memory=request.enable_memory,
        )

        # 4. Extract results
        answer = final_state.get("final_answer", "I was unable to generate a response.")
        raw_citations = final_state.get("citations", [])
        raw_tool_results = final_state.get("tool_results", [])
        memories_used = final_state.get("retrieved_memories", [])
        reasoning_steps = final_state.get("reasoning_steps", [])
        confidence = final_state.get("confidence_score", 1.0)
        tokens = final_state.get("tokens_used", 0)

        # Convert citation dicts → Citation objects
        citations: List[Citation] = []
        for c in raw_citations:
            if isinstance(c, Citation):
                citations.append(c)
            elif isinstance(c, dict):
                try:
                    citations.append(Citation(**c))
                except Exception:
                    pass

        # Convert tool results → ToolCall objects
        tool_calls: List[ToolCall] = []
        for tr in raw_tool_results:
            if isinstance(tr, dict):
                tool_calls.append(ToolCall(
                    tool_name=tr.get("tool_name", "unknown"),
                    tool_input=tr.get("tool_input", {}),
                    tool_output=tr.get("tool_output"),
                    success=tr.get("success", True),
                ))

        # 5. Persist messages
        message_id = str(uuid.uuid4())
        await self._persist_messages(
            conversation_id=conversation_id,
            user_message=request.message,
            assistant_message=answer,
            message_id=message_id,
            citations=citations,
            tool_calls=tool_calls,
            confidence=confidence,
            tokens=tokens,
        )

        # 6. Update conversation title (first message)
        await self._maybe_update_title(conversation_id, request.message)

        return ChatResponse(
            message_id=message_id,
            conversation_id=conversation_id,
            content=answer,
            role="assistant",
            tool_calls=tool_calls,
            citations=citations,
            memories_used=memories_used[:5],
            confidence_score=confidence,
            reasoning_steps=reasoning_steps,
            tokens_used=tokens,
            search_performed=bool(final_state.get("search_results")),
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    async def _resolve_conversation(
        self, user_id: str, conversation_id: Optional[str]
    ) -> str:
        """Return existing conversation ID or create a new one."""
        async with AsyncSessionLocal() as session:
            if conversation_id:
                result = await session.execute(
                    select(Conversation).where(
                        Conversation.id == conversation_id,
                        Conversation.user_id == user_id,
                    )
                )
                conv = result.scalar_one_or_none()
                if conv:
                    return conv.id

            # Create new conversation
            new_conv = Conversation(
                id=str(uuid.uuid4()),
                user_id=user_id,
                title="New Conversation",
            )
            session.add(new_conv)
            await session.commit()
            logger.info(f"Created new conversation {new_conv.id}")
            return new_conv.id

    async def _load_history(self, conversation_id: str) -> List[Dict[str, str]]:
        """Load recent conversation history from the database."""
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.created_at.desc())
                .limit(settings.max_conversation_history)
            )
            messages = result.scalars().all()
            # Reverse to chronological order
            history = [
                {"role": m.role, "content": m.content}
                for m in reversed(messages)
                if m.role in ("user", "assistant")
            ]
            return history

    async def _persist_messages(
        self,
        conversation_id: str,
        user_message: str,
        assistant_message: str,
        message_id: str,
        citations: List[Citation],
        tool_calls: List[ToolCall],
        confidence: float,
        tokens: int,
    ) -> None:
        """Save both the user and assistant messages to the database."""
        async with AsyncSessionLocal() as session:
            user_msg = Message(
                id=str(uuid.uuid4()),
                conversation_id=conversation_id,
                role="user",
                content=user_message,
            )
            assistant_msg = Message(
                id=message_id,
                conversation_id=conversation_id,
                role="assistant",
                content=assistant_message,
                citations=json.dumps([c.model_dump() for c in citations]),
                tool_calls=json.dumps([tc.model_dump() for tc in tool_calls]),
                confidence_score=confidence,
                tokens_used=tokens,
            )
            session.add(user_msg)
            session.add(assistant_msg)
            await session.commit()
            logger.debug(f"Persisted messages to conversation {conversation_id}")

    async def _maybe_update_title(
        self, conversation_id: str, first_message: str
    ) -> None:
        """Update conversation title based on the first user message."""
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(Conversation).where(Conversation.id == conversation_id)
            )
            conv = result.scalar_one_or_none()
            if conv and conv.title == "New Conversation":
                title = first_message[:60] + ("..." if len(first_message) > 60 else "")
                conv.title = title
                await session.commit()


# Singleton
assistant_agent = AssistantAgent()
