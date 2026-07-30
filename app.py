"""
app.py - Streamlit Frontend

A modern, feature-rich chat interface for the AI Assistant.

Features:
  - Real-time chat with streaming-style display
  - Sidebar: conversation history, memory viewer, settings
  - Source citations panel
  - Tool call display
  - Agent reasoning steps viewer
  - Status indicators
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import httpx
import streamlit as st

# ─── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Constants ────────────────────────────────────────────────────────────────

BACKEND_URL = "http://127.0.0.1:8000"
DEFAULT_USER_ID = "default-user-id"
REQUEST_TIMEOUT = 120.0

# ─── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── App background ── */
.stApp {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    color: #e2e8f0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(15, 15, 30, 0.95);
    border-right: 1px solid rgba(99, 102, 241, 0.2);
}

/* ── Chat messages ── */
.user-bubble {
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    color: white;
    padding: 14px 18px;
    border-radius: 18px 18px 4px 18px;
    margin: 8px 0;
    max-width: 80%;
    margin-left: auto;
    box-shadow: 0 4px 15px rgba(79, 70, 229, 0.3);
    font-size: 15px;
    line-height: 1.6;
}

.assistant-bubble {
    background: rgba(30, 30, 55, 0.9);
    border: 1px solid rgba(99, 102, 241, 0.2);
    color: #e2e8f0;
    padding: 14px 18px;
    border-radius: 18px 18px 18px 4px;
    margin: 8px 0;
    max-width: 85%;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
    font-size: 15px;
    line-height: 1.7;
}

/* ── Metadata chips ── */
.chip {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 12px;
    font-size: 11px;
    font-weight: 600;
    margin: 2px;
    font-family: 'JetBrains Mono', monospace;
}
.chip-green  { background: rgba(16,185,129,0.15); color: #10b981; border: 1px solid rgba(16,185,129,0.3); }
.chip-blue   { background: rgba(59,130,246,0.15); color: #60a5fa; border: 1px solid rgba(59,130,246,0.3); }
.chip-purple { background: rgba(139,92,246,0.15); color: #a78bfa; border: 1px solid rgba(139,92,246,0.3); }
.chip-yellow { background: rgba(245,158,11,0.15); color: #fbbf24; border: 1px solid rgba(245,158,11,0.3); }

/* ── Cards ── */
.info-card {
    background: rgba(20, 20, 40, 0.8);
    border: 1px solid rgba(99, 102, 241, 0.15);
    border-radius: 12px;
    padding: 16px;
    margin: 8px 0;
}

/* ── Citation card ── */
.citation-card {
    background: rgba(15, 23, 42, 0.9);
    border-left: 3px solid #6366f1;
    padding: 10px 14px;
    border-radius: 0 8px 8px 0;
    margin: 6px 0;
    font-size: 13px;
}
.citation-card a { color: #818cf8; text-decoration: none; }
.citation-card a:hover { text-decoration: underline; }

/* ── Status indicator ── */
.status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 6px;
}
.status-online  { background: #10b981; box-shadow: 0 0 6px #10b981; }
.status-offline { background: #ef4444; }
.status-loading { background: #f59e0b; animation: pulse 1s infinite; }

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.3; }
}

/* ── Input area ── */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: rgba(20, 20, 40, 0.9) !important;
    border: 1px solid rgba(99, 102, 241, 0.3) !important;
    color: #e2e8f0 !important;
    border-radius: 12px !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(79, 70, 229, 0.4) !important;
}

/* ── Expanders ── */
details {
    background: rgba(20, 20, 40, 0.7) !important;
    border: 1px solid rgba(99, 102, 241, 0.15) !important;
    border-radius: 10px !important;
    padding: 4px 12px !important;
    margin: 4px 0 !important;
}

/* ── Metrics ── */
[data-testid="metric-container"] {
    background: rgba(20, 20, 40, 0.8);
    border: 1px solid rgba(99, 102, 241, 0.15);
    border-radius: 10px;
    padding: 12px;
}

/* ── Header ── */
.main-header {
    text-align: center;
    padding: 10px 0 20px 0;
}
.main-header h1 {
    background: linear-gradient(135deg, #818cf8, #a78bfa, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0;
}
.main-header p {
    color: #94a3b8;
    font-size: 14px;
    margin: 4px 0 0 0;
}

/* ── Scrollable chat ── */
.chat-container {
    height: 65vh;
    overflow-y: auto;
    padding: 10px;
    scroll-behavior: smooth;
}

/* ── Memory pill ── */
.memory-item {
    background: rgba(139, 92, 246, 0.08);
    border: 1px solid rgba(139, 92, 246, 0.2);
    border-radius: 8px;
    padding: 8px 12px;
    margin: 4px 0;
    font-size: 13px;
    color: #c4b5fd;
}
</style>
""", unsafe_allow_html=True)


# ─── Session State ────────────────────────────────────────────────────────────

def init_session():
    defaults = {
        "messages": [],
        "conversation_id": None,
        "conversations": [],
        "memories": [],
        "user_id": DEFAULT_USER_ID,
        "enable_search": True,
        "enable_memory": True,
        "agent_status": "idle",
        "last_response": None,
        "backend_online": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session()


# ─── API Client ───────────────────────────────────────────────────────────────

def api_get(path: str, params: Dict = None) -> Optional[Any]:
    try:
        r = httpx.get(f"{BACKEND_URL}{path}", params=params, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        return r.json()
    except httpx.ConnectError:
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def api_post(path: str, data: Dict) -> Optional[Any]:
    try:
        r = httpx.post(f"{BACKEND_URL}{path}", json=data, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        return r.json()
    except httpx.ConnectError:
        st.error("❌ Cannot connect to backend. Please run `python run_project.py` first.")
        return None
    except httpx.HTTPStatusError as e:
        detail = e.response.json().get("detail", str(e))
        st.error(f"❌ {detail}")
        return None
    except Exception as e:
        st.error(f"❌ Request failed: {e}")
        return None


def api_delete(path: str, params: Dict = None) -> bool:
    try:
        r = httpx.delete(f"{BACKEND_URL}{path}", params=params, timeout=30.0)
        r.raise_for_status()
        return True
    except Exception:
        return False


def check_backend() -> bool:
    health = api_get("/api/health")
    if health:
        st.session_state.backend_online = True
        return True
    st.session_state.backend_online = False
    return False


# ─── Sidebar ─────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("## 🤖 AI Assistant")

        # --- Status ---
        online = st.session_state.backend_online
        status_dot = "status-online" if online else "status-offline"
        status_text = "Online" if online else "Offline"
        st.markdown(
            f'<span class="status-dot {status_dot}"></span>'
            f'<span style="color: {"#10b981" if online else "#ef4444"}; font-size:13px; font-weight:600">'
            f'{status_text}</span>',
            unsafe_allow_html=True,
        )

        if st.button("🔄 Refresh Status"):
            check_backend()
            st.rerun()

        st.divider()

        # --- Settings ---
        st.markdown("### ⚙️ Settings")
        st.session_state.enable_search = st.toggle(
            "🌐 Web Search", value=st.session_state.enable_search
        )
        st.session_state.enable_memory = st.toggle(
            "🧠 Long-Term Memory", value=st.session_state.enable_memory
        )

        st.divider()

        # --- Conversation Controls ---
        st.markdown("### 💬 Conversations")
        if st.button("➕ New Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.conversation_id = None
            st.session_state.last_response = None
            st.rerun()

        # Load conversation list
        if st.button("📂 Load Conversations", use_container_width=True):
            convs = api_get("/api/conversations", {"user_id": st.session_state.user_id})
            if convs:
                st.session_state.conversations = convs

        for conv in st.session_state.conversations[:10]:
            title = conv.get("title", "Untitled")[:35]
            msg_count = conv.get("message_count", 0)
            col1, col2 = st.columns([5, 1])
            with col1:
                if st.button(f"💬 {title}", key=f"conv_{conv['id']}", use_container_width=True):
                    _load_conversation(conv["id"])
            with col2:
                if st.button("🗑", key=f"del_{conv['id']}"):
                    if api_delete(f"/api/conversations/{conv['id']}", {"user_id": st.session_state.user_id}):
                        st.session_state.conversations = [
                            c for c in st.session_state.conversations if c["id"] != conv["id"]
                        ]
                        st.rerun()

        st.divider()

        # --- Memory Viewer ---
        st.markdown("### 🧠 Long-Term Memory")
        if st.button("📖 Load Memories", use_container_width=True):
            mems = api_get("/api/memory", {"user_id": st.session_state.user_id})
            if mems:
                st.session_state.memories = mems

        for mem in st.session_state.memories[:10]:
            content = mem.get("content", "")[:80]
            mem_type = mem.get("memory_type", "general")
            importance = mem.get("importance_score", 0.5)
            st.markdown(
                f'<div class="memory-item">'
                f'<span class="chip chip-purple">{mem_type}</span>'
                f'<span class="chip chip-yellow">{importance:.1f}★</span>'
                f'<br/>{content}{"..." if len(mem.get("content","")) > 80 else ""}'
                f'</div>',
                unsafe_allow_html=True,
            )

        if st.session_state.memories:
            st.caption(f"Showing {min(10, len(st.session_state.memories))} of {len(st.session_state.memories)} memories")

        st.divider()

        # --- Add Memory ---
        st.markdown("### ➕ Add Memory")
        with st.expander("Manual Memory Entry"):
            mem_content = st.text_area("Memory content", height=80, placeholder="Enter something to remember...")
            mem_type = st.selectbox("Type", ["general", "preference", "fact", "context"])
            mem_importance = st.slider("Importance", 0.0, 1.0, 0.7, 0.1)
            if st.button("💾 Save Memory"):
                if mem_content.strip():
                    result = api_post("/api/memory", {
                        "content": mem_content,
                        "memory_type": mem_type,
                        "importance_score": mem_importance,
                        "user_id": st.session_state.user_id,
                    })
                    if result:
                        st.success("Memory saved!")
                        st.session_state.memories = []

        st.divider()
        st.caption(f"AI Assistant v1.0.0 | User: {st.session_state.user_id}")


def _load_conversation(conversation_id: str):
    msgs = api_get(f"/api/conversations/{conversation_id}/messages")
    if msgs:
        st.session_state.messages = []
        st.session_state.conversation_id = conversation_id
        for m in msgs:
            st.session_state.messages.append({
                "role": m["role"],
                "content": m["content"],
                "citations": m.get("citations") or [],
                "tool_calls": m.get("tool_calls") or [],
                "confidence_score": m.get("confidence_score"),
            })
        st.rerun()


# ─── Chat Display ─────────────────────────────────────────────────────────────

def render_message(msg: Dict):
    role = msg.get("role", "user")
    content = msg.get("content", "")
    citations = msg.get("citations") or []
    tool_calls = msg.get("tool_calls") or []
    confidence = msg.get("confidence_score")

    if role == "user":
        st.markdown(
            f'<div class="user-bubble">👤 {content}</div>',
            unsafe_allow_html=True,
        )
    else:
        # Main bubble
        st.markdown(
            f'<div class="assistant-bubble">🤖 {content}</div>',
            unsafe_allow_html=True,
        )

        # Metadata chips
        chips = ""
        if confidence is not None:
            color = "chip-green" if confidence >= 0.8 else "chip-yellow" if confidence >= 0.6 else "chip-yellow"
            chips += f'<span class="chip {color}">⚡ {confidence:.0%} confidence</span>'
        if citations:
            chips += f'<span class="chip chip-blue">📎 {len(citations)} sources</span>'
        if tool_calls:
            tools_used = ", ".join(set(tc.get("tool_name", "?") for tc in tool_calls))
            chips += f'<span class="chip chip-purple">🔧 {tools_used}</span>'
        if chips:
            st.markdown(f'<div style="padding-left:8px">{chips}</div>', unsafe_allow_html=True)

        # Citations
        if citations:
            with st.expander(f"📎 Sources ({len(citations)})"):
                for c in citations:
                    if isinstance(c, dict):
                        verified = "✅" if c.get("verified") else "⚠️"
                        trust = c.get("confidence", 0)
                        st.markdown(
                            f'<div class="citation-card">'
                            f'{verified} <a href="{c.get("url","#")}" target="_blank"><b>{c.get("title","Source")}</b></a><br/>'
                            f'<span style="color:#64748b;font-size:12px">{c.get("domain","")}</span>'
                            f'&nbsp;|&nbsp;Trust: {trust:.0%}<br/>'
                            f'<em style="color:#94a3b8;font-size:12px">{c.get("snippet","")[:200]}</em>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

        # Tool calls
        if tool_calls:
            with st.expander(f"🔧 Tools Used ({len(tool_calls)})"):
                for tc in tool_calls:
                    if isinstance(tc, dict):
                        status = "✅" if tc.get("success", True) else "❌"
                        st.markdown(f"**{status} {tc.get('tool_name', 'unknown')}**")
                        if tc.get("tool_output"):
                            st.markdown(tc["tool_output"])
                        st.divider()


def render_chat_area():
    st.markdown('<div class="main-header"><h1>🤖 AI Assistant</h1><p>Intelligent • Real-Time Search • Long-Term Memory • Tool Calling</p></div>', unsafe_allow_html=True)

    # Metrics row
    if st.session_state.last_response:
        resp = st.session_state.last_response
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("💬 Messages", len(st.session_state.messages))
        col2.metric("🔍 Sources", len(resp.get("citations", [])))
        col3.metric("🔧 Tools Used", len(resp.get("tool_calls", [])))
        tokens = resp.get("tokens_used", 0)
        col4.metric("🪙 Tokens", f"{tokens:,}")

    # Messages
    chat_container = st.container()
    with chat_container:
        if not st.session_state.messages:
            st.markdown("""
            <div style="text-align:center; padding: 60px 20px; color: #475569;">
                <div style="font-size: 4rem; margin-bottom: 16px;">🤖</div>
                <h3 style="color: #818cf8; margin-bottom: 8px;">How can I help you today?</h3>
                <p style="max-width: 400px; margin: 0 auto; font-size:14px">
                    I can answer questions, search the web in real-time, remember our conversations,
                    do calculations, check weather, and much more.
                </p>
                <br/>
                <div style="display:flex; gap:8px; flex-wrap:wrap; justify-content:center; font-size:13px">
                    <span class="chip chip-blue">🌐 Real-time web search</span>
                    <span class="chip chip-purple">🧠 Long-term memory</span>
                    <span class="chip chip-green">🔧 Tool calling</span>
                    <span class="chip chip-yellow">📎 Source citations</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for msg in st.session_state.messages:
                if msg.get("role") in ("user", "assistant"):
                    render_message(msg)

    # Reasoning steps (last response)
    if st.session_state.last_response:
        resp = st.session_state.last_response
        if resp.get("reasoning_steps"):
            with st.expander("🧠 Agent Reasoning Steps"):
                for step in resp["reasoning_steps"]:
                    st.markdown(f"- {step}")
        if resp.get("memories_used"):
            with st.expander(f"🧠 Memories Used ({len(resp['memories_used'])})"):
                for m in resp["memories_used"]:
                    st.markdown(f'<div class="memory-item">{m[:200]}</div>', unsafe_allow_html=True)


def render_input_area():
    st.divider()
    col1, col2 = st.columns([8, 1])
    with col1:
        user_input = st.chat_input(
            "Ask anything... (web search, calculations, weather, memory)",
        )
    if user_input:
        _send_message(user_input)


def _send_message(user_input: str):
    """Send message to backend and update UI."""
    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input,
        "citations": [],
        "tool_calls": [],
    })

    st.session_state.agent_status = "thinking"

    with st.spinner("🤖 Agent thinking..."):
        response = api_post("/api/chat", {
            "message": user_input,
            "conversation_id": st.session_state.conversation_id,
            "user_id": st.session_state.user_id,
            "enable_search": st.session_state.enable_search,
            "enable_memory": st.session_state.enable_memory,
        })

    if response:
        st.session_state.conversation_id = response.get("conversation_id")
        st.session_state.last_response = response
        st.session_state.messages.append({
            "role": "assistant",
            "content": response.get("content", ""),
            "citations": response.get("citations", []),
            "tool_calls": response.get("tool_calls", []),
            "confidence_score": response.get("confidence_score"),
        })
        st.session_state.agent_status = "idle"
    else:
        st.session_state.agent_status = "idle"

    st.rerun()


# ─── Direct Search Tab ────────────────────────────────────────────────────────

def render_search_tab():
    st.markdown("## 🔍 Direct Web Search")
    query = st.text_input("Search query", placeholder="Enter your search query...")
    max_results = st.slider("Max results", 1, 10, 5)

    if st.button("🔍 Search Now") and query:
        with st.spinner("Searching the web..."):
            result = api_post("/api/search", {
                "query": query,
                "max_results": max_results,
                "user_id": st.session_state.user_id,
            })
        if result:
            st.success(f"Found {result.get('total_results', 0)} results in {result.get('search_time_ms', 0):.0f}ms")
            for r in result.get("results", []):
                verified = "✅" if r.get("verified") else "⚠️"
                trust = r.get("confidence", 0)
                st.markdown(
                    f'<div class="citation-card">'
                    f'{verified} <a href="{r.get("url","#")}" target="_blank"><b>{r.get("title","Source")}</b></a><br/>'
                    f'<span style="color:#64748b;font-size:12px">{r.get("domain","")} | Trust: {trust:.0%}</span><br/>'
                    f'<em style="color:#94a3b8;font-size:13px">{r.get("snippet","")[:300]}</em>'
                    f'</div>',
                    unsafe_allow_html=True,
                )


# ─── Settings Tab ────────────────────────────────────────────────────────────

def render_settings_tab():
    st.markdown("## ⚙️ User Settings")
    settings_data = api_get("/api/settings", {"user_id": st.session_state.user_id})
    if not settings_data:
        st.warning("Could not load settings (backend may be offline).")
        return

    col1, col2 = st.columns(2)
    with col1:
        model = st.selectbox("Preferred Model", ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo"], index=0)
        temperature = st.slider("Temperature", 0.0, 2.0, settings_data.get("temperature", 0.7), 0.1)
        max_search = st.slider("Max Search Results", 1, 10, settings_data.get("max_search_results", 5))
    with col2:
        enable_memory = st.toggle("Enable Memory", value=settings_data.get("enable_memory", True))
        enable_search = st.toggle("Enable Web Search", value=settings_data.get("enable_search", True))
        enable_citations = st.toggle("Show Citations", value=settings_data.get("enable_citations", True))
        theme = st.selectbox("Theme", ["dark", "light"], index=0)

    if st.button("💾 Save Settings"):
        result = api_post("/api/settings", {
            "preferred_model": model,
            "temperature": temperature,
            "enable_memory": enable_memory,
            "enable_search": enable_search,
            "enable_citations": enable_citations,
            "max_search_results": max_search,
            "theme": theme,
        })
        if result:
            st.success("✅ Settings saved!")


# ─── Health Tab ───────────────────────────────────────────────────────────────

def render_health_tab():
    st.markdown("## 🏥 System Health")
    health = api_get("/api/health")
    if not health:
        st.error("❌ Backend is offline. Start it with `python run_project.py`")
        return

    status_color = "#10b981" if health.get("status") == "ok" else "#f59e0b"
    st.markdown(
        f'<h3 style="color:{status_color}">System Status: {health.get("status","unknown").upper()}</h3>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    checks = {
        "🤖 OpenAI API": health.get("openai_configured"),
        "🔍 Tavily Search": health.get("tavily_configured"),
        "🗄️ Database": health.get("database_ok"),
        "🧠 ChromaDB": health.get("chromadb_ok"),
    }
    items = list(checks.items())
    for i, (name, ok) in enumerate(items):
        col = col1 if i < 2 else col2
        with col:
            icon = "✅" if ok else "❌"
            st.markdown(f"{icon} **{name}**")

    st.divider()
    st.markdown(f"**Version:** {health.get('version', 'N/A')}")
    st.markdown(f"**Timestamp:** {health.get('timestamp', '')}")

    if not health.get("openai_configured"):
        st.warning("⚠️ OPENAI_API_KEY not configured. Add it to your .env file.")
    if not health.get("tavily_configured"):
        st.info("ℹ️ TAVILY_API_KEY not configured. Web search will use mock data.")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    # Check backend on first load
    if "backend_checked" not in st.session_state:
        check_backend()
        st.session_state.backend_checked = True

    render_sidebar()

    # Main content tabs
    tab_chat, tab_search, tab_settings, tab_health = st.tabs([
        "💬 Chat", "🔍 Web Search", "⚙️ Settings", "🏥 Health"
    ])

    with tab_chat:
        render_chat_area()
        render_input_area()

    with tab_search:
        render_search_tab()

    with tab_settings:
        render_settings_tab()

    with tab_health:
        render_health_tab()


if __name__ == "__main__":
    main()
