"""
AutoResearch Loop — Configuration
All settings in one place. Override via environment variables or CLI args.
"""

import os

# Load .env file if it exists
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # python-dotenv not installed — fall back to system env vars
    pass

# ─── LLM Settings (Google Gemini — Free API) ────────────────────
# Sign up at https://ai.google.dev → Get API Key
# Free tier: 1,500 RPD, 1M TPM, 15 RPM — no credit card needed
# Uses OpenAI-compatible endpoint via Google's compatibility layer
NVIDIA_API_KEY = os.environ.get("GEMINI_API_KEY", "")
NVIDIA_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

# Gemini model choices (free tier):
#   "gemini-2.0-flash"    — fast, 1M context, best for high-volume (15 RPM)
#   "gemini-2.5-flash"    — latest, stronger reasoning (10 RPM)
MODEL_MUTATOR = "gemini-2.0-flash"    # Needs creativity, 1 call/iter
MODEL_RUNNER = "gemini-2.0-flash"     # JSON extraction, 20 calls/iter

MAX_TOKENS = 2048
TEMPERATURE_MUTATOR = 0.9     # Higher = more creative mutations
TEMPERATURE_RUNNER = 0.0      # Zero = deterministic extraction

# Rate limit protection — Gemini free tier allows 15 RPM
API_DELAY_SECONDS = 4         # seconds between calls (keeps under 15 RPM)

# ─── Loop Settings ──────────────────────────────────────────────
MAX_ITERATIONS = 50           # Max number of loop iterations
TIME_LIMIT_SECONDS = 8 * 3600 # 8 hours max runtime
PLATEAU_THRESHOLD = 10        # Stop after N iterations with no improvement
SCORE_TARGET = 0.95           # Stop if score reaches this level

# ─── Paths ──────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PROMPTS_DIR = os.path.join(BASE_DIR, "prompts")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

EVAL_DATASET_PATH = os.path.join(DATA_DIR, "evaluation_dataset.json")
SEED_PROMPT_PATH = os.path.join(PROMPTS_DIR, "seed_prompt.txt")
EXPERIMENTS_DB_PATH = os.path.join(RESULTS_DIR, "experiments.db")
BEST_PROMPT_PATH = os.path.join(RESULTS_DIR, "best_prompt.txt")
IMPROVEMENT_CHART_PATH = os.path.join(RESULTS_DIR, "improvement_chart.png")

# ─── Evaluation Settings ───────────────────────────────────────
# Fields to extract and score against ground truth
EXTRACTION_FIELDS = [
    "medication",
    "dosage",
    "in_stock",
    "generic_available",
    "generic_name",
    "quantity",
    "notes",
]

# Weight per field (all equal by default, adjust if some fields matter more)
FIELD_WEIGHTS = {
    "medication": 1.0,
    "dosage": 1.0,
    "in_stock": 2.0,       # Most important — this is the core answer
    "generic_available": 1.0,
    "generic_name": 1.0,
    "quantity": 1.0,
    "notes": 0.5,          # Least important — often subjective
}

# ─── API Server Settings ───────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = int(os.environ.get("PORT", 8000))