"""
langgraph_workflow.py - LangGraph Agentic Workflow

Implements a stateful multi-node workflow using LangGraph:

  [start]
     │
  analyze_intent
     │
  retrieve_memory
     │
  decide_search ──yes──► web_search ──► verify_sources
     │                                       │
     no                                      │
     │◄──────────────────────────────────────┘
  decide_tool ──yes──► execute_tool
     │                      │
     no                     │
     │◄─────────────────────┘
  generate_response
     │
  store_memory
     │
  [end]

Each node receives/returns the shared AgentState dict.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from loguru import logger

from backend.config import settings
from backend.models.schemas import AgentState, Citation, ToolCall
from backend.tools.calculator_tool import calculate, format_calculator_result
from backend.tools.memory_tool import retrieve_memories
from backend.tools.search_tool import format_search_results_for_llm, web_search
from backend.tools.time_tool import format_time_result, get_current_time
from backend.tools.weather_tool import format_weather_result, get_weather


# ─── LangGraph State (TypedDict for graph compatibility) ─────────────────────

class GraphState(TypedDict, total=False):
    user_message: str
    user_id: str
    conversation_id: str
    enable_search: bool
    enable_memory: bool
    intent: str
    needs_search: bool
    needs_tool: bool
    tool_name: str
    tool_input: Dict[str, Any]
    retrieved_memories: List[str]
    search_results: List[Dict[str, Any]]
    tool_results: List[Dict[str, Any]]
    reasoning_steps: List[str]
    final_answer: str
    citations: List[Dict[str, Any]]
    confidence_score: float
    tokens_used: int
    conversation_history: List[Dict[str, str]]


# ─── LLM helper ──────────────────────────────────────────────────────────────

def _get_llm(temperature: float = 0.7) -> ChatOpenAI:
    if not settings.has_openai_key:
        raise ValueError(
            "OPENAI_API_KEY is not configured. Please add it to your .env file."
        )
    return ChatOpenAI(
        model=settings.openai_model,
        temperature=temperature,
        max_tokens=settings.openai_max_tokens,
        api_key=settings.openai_api_key,
    )


def _build_history_messages(history: List[Dict[str, str]]) -> List:
    """Convert stored conversation history to LangChain messages."""
    messages = []
    for turn in history[-settings.max_conversation_history:]:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


# ─── Node 1: Analyze Intent ───────────────────────────────────────────────────

async def analyze_intent(state: GraphState) -> GraphState:
    """Classify the user's intent and decide what capabilities to activate."""
    logger.debug("Node: analyze_intent")
    user_msg = state.get("user_message", "")
    steps = state.get("reasoning_steps", [])

    prompt = f"""Analyze this user message and respond with a JSON object:

User message: "{user_msg}"

Respond ONLY with valid JSON (no markdown):
{{
  "intent": "<one of: factual_question | calculation | weather | time | search_needed | memory_query | general_chat | code_help | creative>",
  "needs_search": <true if current/real-time information is needed>,
  "needs_tool": <true if a specific tool should be called>,
  "tool_name": "<calculator|weather|time|memory|null>",
  "tool_input": {{}},
  "reasoning": "<brief 1-sentence explanation>"
}}

Rules:
- needs_search=true for: current events, recent news, live data, prices, weather from web, anything needing up-to-date info
- tool_name="calculator" for: math expressions
- tool_name="weather" for: weather queries (extract location in tool_input as {{"location": "..."}})
- tool_name="time" for: current date/time questions
- tool_name="memory" for: "do you remember...", "what do you know about me..."
- tool_name=null otherwise
"""

    try:
        llm = _get_llm(temperature=0.1)
        response = await llm.ainvoke([SystemMessage(content=prompt)])
        text = response.content.strip()

        # Strip markdown fences if present
        text = re.sub(r"```(?:json)?", "", text).strip().rstrip("```").strip()
        analysis = json.loads(text)

        steps.append(f"🎯 Intent: {analysis.get('intent', 'unknown')} — {analysis.get('reasoning', '')}")
        state["intent"] = analysis.get("intent", "general_chat")
        state["needs_search"] = analysis.get("needs_search", False) and state.get("enable_search", True)
        state["needs_tool"] = analysis.get("needs_tool", False)
        state["tool_name"] = analysis.get("tool_name") or ""
        state["tool_input"] = analysis.get("tool_input") or {}
        state["reasoning_steps"] = steps
        state["tokens_used"] = state.get("tokens_used", 0) + (response.usage_metadata or {}).get("total_tokens", 0)

    except Exception as e:
        logger.error(f"Intent analysis error: {e}")
        steps.append(f"⚠️ Intent analysis failed: {e} — defaulting to general_chat")
        state["intent"] = "general_chat"
        state["needs_search"] = False
        state["needs_tool"] = False
        state["reasoning_steps"] = steps

    return state


# ─── Node 2: Retrieve Memory ──────────────────────────────────────────────────

async def retrieve_memory(state: GraphState) -> GraphState:
    """Fetch relevant long-term memories for context."""
    logger.debug("Node: retrieve_memory")
    if not state.get("enable_memory", True):
        return state

    steps = state.get("reasoning_steps", [])
    try:
        result = await retrieve_memories(
            query=state.get("user_message", ""),
            user_id=state.get("user_id", "default-user-id"),
            top_k=settings.max_memory_results,
        )
        memory_texts = [m["content"] for m in result.get("memories", [])]
        state["retrieved_memories"] = memory_texts
        if memory_texts:
            steps.append(f"🧠 Retrieved {len(memory_texts)} relevant memories.")
        else:
            steps.append("🧠 No relevant memories found.")
        state["reasoning_steps"] = steps
    except Exception as e:
        logger.error(f"Memory retrieval error: {e}")
        state["retrieved_memories"] = []

    return state


# ─── Node 3: Web Search ────────────────────────────────────────────────────────

async def perform_web_search(state: GraphState) -> GraphState:
    """Execute a real-time web search and store results."""
    logger.debug("Node: perform_web_search")
    steps = state.get("reasoning_steps", [])

    try:
        search_data = await web_search(
            query=state.get("user_message", ""),
            max_results=settings.max_search_results,
        )
        raw_results = []
        for c in search_data.get("results", []):
            if isinstance(c, Citation):
                raw_results.append(c.model_dump())
            else:
                raw_results.append(c)

        state["search_results"] = raw_results
        state["citations"] = raw_results
        count = len(raw_results)
        steps.append(f"🔍 Web search returned {count} results in {search_data.get('search_time_ms', 0):.0f}ms.")
        state["reasoning_steps"] = steps
    except Exception as e:
        logger.error(f"Web search node error: {e}")
        state["search_results"] = []
        steps.append(f"⚠️ Web search failed: {e}")
        state["reasoning_steps"] = steps

    return state


# ─── Node 4: Execute Tool ─────────────────────────────────────────────────────

async def execute_tool(state: GraphState) -> GraphState:
    """Call the appropriate tool based on intent analysis."""
    logger.debug("Node: execute_tool")
    tool_name = state.get("tool_name", "")
    tool_input = state.get("tool_input", {})
    steps = state.get("reasoning_steps", [])
    tool_results = state.get("tool_results", [])

    if not tool_name:
        return state

    try:
        if tool_name == "calculator":
            expr = tool_input.get("expression", state.get("user_message", ""))
            result = calculate(expr)
            output = format_calculator_result(result)
            tool_results.append({
                "tool_name": "calculator",
                "tool_input": tool_input,
                "tool_output": output,
                "success": result.get("error") is None,
            })
            steps.append(f"🧮 Calculator: {expr} = {result.get('formatted_result', 'error')}")

        elif tool_name == "weather":
            location = tool_input.get("location", "London")
            result = await get_weather(location)
            output = format_weather_result(result)
            tool_results.append({
                "tool_name": "weather",
                "tool_input": tool_input,
                "tool_output": output,
                "success": result.get("error") is None,
            })
            steps.append(f"🌤️ Weather fetched for {location}")

        elif tool_name == "time":
            result = get_current_time()
            output = format_time_result(result)
            tool_results.append({
                "tool_name": "time",
                "tool_input": {},
                "tool_output": output,
                "success": True,
            })
            steps.append(f"🕐 Time retrieved: {result.get('utc', '')}")

        elif tool_name == "memory":
            result = await retrieve_memories(
                query=state.get("user_message", ""),
                user_id=state.get("user_id", "default-user-id"),
            )
            output = result.get("summary", "No memories found.")
            tool_results.append({
                "tool_name": "memory",
                "tool_input": tool_input,
                "tool_output": output,
                "success": True,
            })
            steps.append(f"🧠 Memory tool: found {result.get('count', 0)} memories.")

        else:
            steps.append(f"⚠️ Unknown tool: {tool_name}")

    except Exception as e:
        logger.error(f"Tool execution error ({tool_name}): {e}")
        steps.append(f"❌ Tool '{tool_name}' failed: {e}")

    state["tool_results"] = tool_results
    state["reasoning_steps"] = steps
    return state


# ─── Node 5: Verify Sources ────────────────────────────────────────────────────

async def verify_sources(state: GraphState) -> GraphState:
    """Cross-check search results for consistency."""
    logger.debug("Node: verify_sources")
    citations = state.get("citations", [])
    steps = state.get("reasoning_steps", [])

    if len(citations) >= 2:
        # Already handled in search_tool._verify_sources
        steps.append(f"✅ Source verification: {len(citations)} sources cross-checked.")
    elif len(citations) == 1:
        steps.append("⚠️ Only 1 source found – confidence reduced.")
        state["confidence_score"] = min(state.get("confidence_score", 1.0), 0.75)
    else:
        steps.append("ℹ️ No web sources – using model knowledge.")

    state["reasoning_steps"] = steps
    return state


# ─── Node 6: Generate Response ────────────────────────────────────────────────

async def generate_response(state: GraphState) -> GraphState:
    """Synthesize all context into a final, cited, well-reasoned response."""
    logger.debug("Node: generate_response")
    steps = state.get("reasoning_steps", [])

    # --- Build context sections ---
    context_parts = []

    if state.get("retrieved_memories"):
        mems = "\n".join(f"- {m}" for m in state["retrieved_memories"])
        context_parts.append(f"**Relevant memories about the user:**\n{mems}")

    if state.get("search_results"):
        search_ctx = "**Web Search Results:**\n"
        for i, r in enumerate(state["search_results"][:5], 1):
            if isinstance(r, dict):
                search_ctx += (
                    f"\n{i}. [{r.get('title', 'Source')}]({r.get('url', '')})\n"
                    f"   {r.get('snippet', '')[:300]}\n"
                )
        context_parts.append(search_ctx)

    if state.get("tool_results"):
        tool_ctx = "**Tool Results:**\n"
        for tr in state["tool_results"]:
            tool_ctx += f"\n[{tr.get('tool_name', 'tool')}]: {tr.get('tool_output', '')}\n"
        context_parts.append(tool_ctx)

    context_block = "\n\n---\n\n".join(context_parts)

    system_prompt = """You are an intelligent AI assistant with access to real-time web search, long-term memory, and specialized tools.

Your responsibilities:
1. Answer the user's question accurately and completely
2. Use ALL provided context (memories, search results, tool outputs)
3. When using web sources, naturally cite them inline as [Source Name](URL)
4. Be conversational yet informative
5. If search results are available, prefer them over your training knowledge for current events
6. Format your response clearly with markdown where appropriate
7. Be honest about uncertainty

Always be helpful, accurate, and cite your sources when using web information."""

    user_prompt = f"""User message: {state.get('user_message', '')}

{context_block if context_block else 'No additional context available.'}

Please provide a comprehensive, accurate response."""

    history_messages = _build_history_messages(state.get("conversation_history", []))

    try:
        llm = _get_llm(temperature=settings.openai_temperature)
        messages = [SystemMessage(content=system_prompt)] + history_messages + [HumanMessage(content=user_prompt)]
        response = await llm.ainvoke(messages)
        answer = response.content

        tokens = (response.usage_metadata or {}).get("total_tokens", 0)
        state["tokens_used"] = state.get("tokens_used", 0) + tokens
        state["final_answer"] = answer
        steps.append(f"✍️ Response generated ({tokens} tokens).")
        state["reasoning_steps"] = steps

    except Exception as e:
        logger.error(f"Response generation error: {e}")
        state["final_answer"] = (
            f"I encountered an error generating a response: {e}\n\n"
            "Please ensure your OPENAI_API_KEY is configured correctly in the .env file."
        )
        state["confidence_score"] = 0.0
        steps.append(f"❌ Generation failed: {e}")
        state["reasoning_steps"] = steps

    return state


# ─── Node 7: Store Memory ──────────────────────────────────────────────────────

async def store_memory_node(state: GraphState) -> GraphState:
    """Auto-extract and store memorable facts from this conversation turn."""
    logger.debug("Node: store_memory_node")
    if not state.get("enable_memory", True):
        return state

    try:
        from backend.memory.memory_manager import memory_manager
        await memory_manager.extract_and_store_from_conversation(
            user_message=state.get("user_message", ""),
            assistant_message=state.get("final_answer", ""),
            user_id=state.get("user_id", "default-user-id"),
        )
    except Exception as e:
        logger.warning(f"Auto memory store failed: {e}")

    return state


# ─── Routing Functions ────────────────────────────────────────────────────────

def route_after_intent(state: GraphState) -> Literal["perform_web_search", "execute_tool", "generate_response"]:
    if state.get("needs_search"):
        return "perform_web_search"
    if state.get("needs_tool") and state.get("tool_name"):
        return "execute_tool"
    return "generate_response"


def route_after_search(state: GraphState) -> Literal["execute_tool", "verify_sources"]:
    if state.get("needs_tool") and state.get("tool_name"):
        return "execute_tool"
    return "verify_sources"


def route_after_tool(state: GraphState) -> Literal["verify_sources", "generate_response"]:
    if state.get("search_results"):
        return "verify_sources"
    return "generate_response"


# ─── Build Graph ──────────────────────────────────────────────────────────────

def build_workflow() -> Any:
    """Construct and compile the LangGraph workflow."""
    builder = StateGraph(GraphState)

    # Add nodes
    builder.add_node("analyze_intent", analyze_intent)
    builder.add_node("retrieve_memory", retrieve_memory)
    builder.add_node("perform_web_search", perform_web_search)
    builder.add_node("execute_tool", execute_tool)
    builder.add_node("verify_sources", verify_sources)
    builder.add_node("generate_response", generate_response)
    builder.add_node("store_memory_node", store_memory_node)

    # Entry point
    builder.add_edge(START, "analyze_intent")
    builder.add_edge("analyze_intent", "retrieve_memory")

    # Conditional routing after memory retrieval
    builder.add_conditional_edges(
        "retrieve_memory",
        route_after_intent,
        {
            "perform_web_search": "perform_web_search",
            "execute_tool": "execute_tool",
            "generate_response": "generate_response",
        },
    )

    # After search, optionally run tool or go to verification
    builder.add_conditional_edges(
        "perform_web_search",
        route_after_search,
        {
            "execute_tool": "execute_tool",
            "verify_sources": "verify_sources",
        },
    )

    # After tool, go to verify (if search was also done) or generate
    builder.add_conditional_edges(
        "execute_tool",
        route_after_tool,
        {
            "verify_sources": "verify_sources",
            "generate_response": "generate_response",
        },
    )

    builder.add_edge("verify_sources", "generate_response")
    builder.add_edge("generate_response", "store_memory_node")
    builder.add_edge("store_memory_node", END)

    return builder.compile()


# Compiled workflow singleton
workflow = build_workflow()


# ─── Public Interface ─────────────────────────────────────────────────────────

async def run_agent(
    user_message: str,
    user_id: str = "default-user-id",
    conversation_id: str = "",
    conversation_history: Optional[List[Dict[str, str]]] = None,
    enable_search: bool = True,
    enable_memory: bool = True,
) -> GraphState:
    """
    Run the full agentic workflow for a user message.

    Returns the final GraphState with all results populated.
    """
    from typing import Optional  # re-import for function signature

    initial_state: GraphState = {
        "user_message": user_message,
        "user_id": user_id,
        "conversation_id": conversation_id,
        "enable_search": enable_search,
        "enable_memory": enable_memory,
        "intent": "",
        "needs_search": False,
        "needs_tool": False,
        "tool_name": "",
        "tool_input": {},
        "retrieved_memories": [],
        "search_results": [],
        "tool_results": [],
        "reasoning_steps": [],
        "final_answer": "",
        "citations": [],
        "confidence_score": 1.0,
        "tokens_used": 0,
        "conversation_history": conversation_history or [],
    }

    try:
        logger.info(f"Running agent for user={user_id}, msg='{user_message[:60]}...'")
        final_state = await workflow.ainvoke(initial_state)
        logger.info(f"Agent completed. Tokens used: {final_state.get('tokens_used', 0)}")
        return final_state
    except Exception as e:
        logger.error(f"Workflow execution error: {e}")
        initial_state["final_answer"] = f"Agent error: {e}"
        initial_state["confidence_score"] = 0.0
        return initial_state


# Fix missing Optional import at module level
from typing import Optional, List, Dict
