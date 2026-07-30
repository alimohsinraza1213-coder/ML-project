"""
run_project.py - Project Launcher

Starts both the FastAPI backend and Streamlit frontend as subprocesses.
Handles graceful shutdown on Ctrl+C.

Usage:
    python run_project.py
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

# ─── Colours (ANSI) ──────────────────────────────────────────────────────────

RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[92m"
BLUE   = "\033[94m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
PURPLE = "\033[95m"


def cprint(color: str, msg: str):
    print(f"{color}{msg}{RESET}", flush=True)


# ─── Banner ──────────────────────────────────────────────────────────────────

def print_banner():
    cprint(PURPLE, """
╔══════════════════════════════════════════════════════════════╗
║          🤖  INTELLIGENT AI ASSISTANT  v1.0.0               ║
║   Real-Time Search · Long-Term Memory · Tool Calling         ║
║   LangGraph · FastAPI · ChromaDB · Streamlit                 ║
╚══════════════════════════════════════════════════════════════╝
""")


# ─── Environment Check ───────────────────────────────────────────────────────

def check_env():
    """Verify .env file and critical dependencies."""
    env_path = Path(".env")
    if not env_path.exists():
        cprint(YELLOW, "⚠️  .env file not found. Copying from .env.example...")
        example = Path(".env.example")
        if example.exists():
            env_path.write_text(example.read_text())
            cprint(GREEN, "✅ .env created from .env.example")
            cprint(YELLOW, "   Edit .env and add your OPENAI_API_KEY before using the agent.")
        else:
            cprint(RED, "❌ .env.example not found either. Please create a .env file manually.")

    # Check for required packages
    try:
        import fastapi, streamlit, langgraph, chromadb
        cprint(GREEN, "✅ Core dependencies verified.")
    except ImportError as e:
        cprint(RED, f"❌ Missing dependency: {e}")
        cprint(YELLOW, "   Run: pip install -r requirements.txt")
        sys.exit(1)


# ─── Process Launchers ────────────────────────────────────────────────────────

def start_backend() -> subprocess.Popen:
    """Start the FastAPI backend server."""
    cprint(BLUE, "🚀 Starting FastAPI backend on http://127.0.0.1:8000 ...")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path.cwd())

    proc = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn",
            "backend.main:app",
            "--host", "127.0.0.1",
            "--port", "8000",
            "--log-level", "info",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    return proc


def start_frontend() -> subprocess.Popen:
    """Start the Streamlit frontend."""
    cprint(BLUE, "🚀 Starting Streamlit frontend on http://localhost:8501 ...")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path.cwd())

    proc = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run",
            "frontend/app.py",
            "--server.port", "8501",
            "--server.address", "localhost",
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
            "--theme.base", "dark",
            "--theme.primaryColor", "#6366f1",
            "--theme.backgroundColor", "#0f0f1a",
            "--theme.secondaryBackgroundColor", "#1a1a2e",
            "--theme.textColor", "#e2e8f0",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    return proc


# ─── Log Relay ────────────────────────────────────────────────────────────────

import threading


def relay_logs(proc: subprocess.Popen, prefix: str, color: str):
    """Print subprocess stdout in real time with a coloured prefix."""
    for line in iter(proc.stdout.readline, ""):
        if line.strip():
            print(f"{color}[{prefix}]{RESET} {line.rstrip()}", flush=True)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print_banner()
    check_env()

    # Create required directories
    for d in ["logs", "chroma_db"]:
        Path(d).mkdir(exist_ok=True)

    processes = []
    threads = []

    try:
        # 1. Start backend
        backend_proc = start_backend()
        processes.append(backend_proc)
        t = threading.Thread(target=relay_logs, args=(backend_proc, "BACKEND", BLUE), daemon=True)
        t.start()
        threads.append(t)

        # 2. Wait for backend to be ready
        cprint(YELLOW, "⏳ Waiting for backend to start...")
        time.sleep(4)

        # 3. Start frontend
        frontend_proc = start_frontend()
        processes.append(frontend_proc)
        t2 = threading.Thread(target=relay_logs, args=(frontend_proc, "FRONTEND", CYAN), daemon=True)
        t2.start()
        threads.append(t2)

        time.sleep(3)
        cprint(GREEN, """
╔══════════════════════════════════════════════════════════════╗
║  ✅  AI ASSISTANT IS RUNNING                                  ║
║                                                              ║
║  📡 Backend API  → http://127.0.0.1:8000                     ║
║  📚 API Docs     → http://127.0.0.1:8000/docs                ║
║  💬 Chat UI      → http://localhost:8501                     ║
║                                                              ║
║  Press Ctrl+C to stop all services                           ║
╚══════════════════════════════════════════════════════════════╝
""")

        # 4. Keep running until killed
        while True:
            # Check if processes are still alive
            for proc in processes:
                if proc.poll() is not None:
                    cprint(RED, f"❌ A process exited unexpectedly (code {proc.returncode}).")
            time.sleep(2)

    except KeyboardInterrupt:
        cprint(YELLOW, "\n\n⛔ Shutting down AI Assistant...")

    finally:
        for proc in processes:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        cprint(GREEN, "✅ All services stopped. Goodbye!")


if __name__ == "__main__":
    main()
