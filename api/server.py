"""
Dashboard API Server — FastAPI
Serves experiment data from SQLite AND the React dashboard.

Run: python api/server.py
Then open: http://localhost:8000
"""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import uvicorn

from config import API_HOST, API_PORT, EXPERIMENTS_DB_PATH, RESULTS_DIR
from core.logger import Logger
from agents.memory import MemoryStore

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = FastAPI(title="AutoResearch Loop Dashboard API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

logger = Logger()
memory = MemoryStore()


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    """Serve the React dashboard."""
    html_path = os.path.join(BASE_DIR, "dashboard", "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/status")
def get_status():
    """Overall loop status."""
    run_info = logger.get_run_info()
    mem_stats = memory.get_stats()
    return {
        "run_info": run_info,
        "memory_stats": mem_stats,
        "db_exists": os.path.exists(EXPERIMENTS_DB_PATH),
    }


@app.get("/api/iterations")
def get_iterations():
    """All iteration summaries."""
    return logger.get_all_iterations()


@app.get("/api/iterations/{iteration}")
def get_iteration_detail(iteration: int):
    """Full detail for one iteration."""
    detail = logger.get_iteration_detail(iteration)
    if detail is None:
        return {"error": "Iteration not found"}
    return detail


@app.get("/api/scores")
def get_score_history():
    """Score history for charting."""
    return logger.get_score_history()


@app.get("/api/prompt/{iteration}")
def get_prompt(iteration: int):
    """Prompt text at a specific iteration."""
    prompt = logger.get_prompt_at_iteration(iteration)
    if prompt is None:
        return {"error": "Iteration not found"}
    return {"iteration": iteration, "prompt": prompt}


@app.get("/api/prompt/compare/{iter_a}/{iter_b}")
def compare_prompts(iter_a: int, iter_b: int):
    """Compare prompts at two iterations."""
    return {
        "iter_a": {"iteration": iter_a, "prompt": logger.get_prompt_at_iteration(iter_a)},
        "iter_b": {"iteration": iter_b, "prompt": logger.get_prompt_at_iteration(iter_b)},
    }


@app.get("/api/memory/skills")
def get_skills():
    return memory.get_skills(limit=10)


@app.get("/api/memory/anti-patterns")
def get_anti_patterns():
    return memory.get_anti_patterns(limit=10)


@app.get("/api/memory/insights")
def get_insights():
    return memory.get_insights()


@app.get("/api/memory/trends")
def get_transcript_trends():
    return memory.get_transcript_trends(min_iterations=1)


@app.get("/api/memory/problematic")
def get_problematic():
    return memory.get_problematic_transcripts()


@app.get("/api/best-prompt")
def get_best_prompt():
    from config import BEST_PROMPT_PATH
    if os.path.exists(BEST_PROMPT_PATH):
        with open(BEST_PROMPT_PATH) as f:
            return {"prompt": f.read(), "path": BEST_PROMPT_PATH}
    return {"prompt": None, "path": BEST_PROMPT_PATH}


if __name__ == "__main__":
    print(f"\n  🚀 AutoResearch Loop Dashboard")
    print(f"  ───────────────────────────────")
    print(f"  Dashboard → http://localhost:{API_PORT}")
    print(f"  API       → http://localhost:{API_PORT}/api/status")
    print(f"  Database  → {EXPERIMENTS_DB_PATH}\n")
    uvicorn.run(app, host=API_HOST, port=API_PORT, log_level="warning")