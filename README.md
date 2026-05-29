# AutoResearch Loop Engine

A self-improving AI system that automatically optimizes prompts for extracting structured medication data from pharmacy call transcripts — **without human intervention**.

Built as a demonstration of the **auto-research loop** pattern: an autonomous agent that iterates against a metric, keeps what works, discards what doesn't, and gets better overnight while you sleep.

---

## The Problem

Medfinder's voice AI agents call pharmacies to check medication stock. Each call produces a raw transcript via speech-to-text. An LLM then parses that transcript into structured data — medication name, dosage, stock status, quantity — using an **extraction prompt**.

The quality of that prompt directly determines whether patients get correct information. Today, improving the prompt is manual: an engineer listens to failed calls, identifies patterns, tweaks the prompt, and tests again. This is slow, doesn't scale, and a 10-person team can't afford to spend engineering hours on it.

## The Solution

This system replaces the manual improvement cycle with an **autonomous loop** that runs overnight:

```
┌──────────────────────────────────────────────────────────────┐
│                                                               │
│   1. MUTATE  →  Mutator Agent proposes a prompt change       │
│                 (informed by memory, skills, and failures)    │
│                                                               │
│   2. TEST    →  Runner Agent tests it against 20 transcripts │
│                                                               │
│   3. SCORE   →  Evaluator compares outputs to ground truth   │
│                                                               │
│   4. DECIDE  →  Gatekeeper: improved → KEEP, else → REVERT  │
│                                                               │
│   5. LEARN   →  Memory stores skills, anti-patterns, trends  │
│                                                               │
│   6. REPEAT  →  Loop continues until target or time limit    │
│                                                               │
└──────────────────────────────────────────────────────────────┘
```

You press start at 6pm. By 9am, the prompt went from 77% → 92% accuracy. No human touched anything.

---

## Architecture

### Agents

| Agent | Role | Powered By |
|-------|------|------------|
| **Mutator** | Analyzes failure patterns, proposes strategic prompt changes | LLM (Gemini 2.0 Flash) |
| **Runner** | Executes the proposed prompt against all 20 evaluation transcripts | LLM (Gemini 2.0 Flash) |
| **Evaluator** | Scores extracted data against ground truth, field by field | Pure Python (deterministic) |
| **Orchestrator** | Manages the loop lifecycle, coordinates all agents | Pure Python |

### Memory System

The Mutator gets smarter over time through 4 types of persistent memory:

| Memory Type | What It Stores | Example |
|-------------|---------------|---------|
| **Short-Term** | Last 10 experiment results | "Iter 14: +0.08, KEPT" |
| **Long-Term Insights** | Field difficulty rankings, persistent failures, mutation category success rates | "generic_name: 42% accuracy — worst field" |
| **Learned Skills** | Proven strategies auto-discovered from successful mutations | "Generic Detection: +0.08 at iter 14, reused 3x" |
| **Anti-Patterns** | Failed approaches that should not be repeated | "🚫 Few-shot examples: failed 3x (iters 5, 12, 23)" |

### Gatekeeper

Pure logic — no LLM. Decides keep/revert with strict rules:

- Score improved → **KEEP**, reset plateau counter
- Score decreased or tied → **REVERT**, increment plateau
- Ties go to the incumbent (prevents prompt drift without improvement)

Stops the loop when: max iterations reached, time limit hit, score plateau detected, or target score achieved.

### Dashboard

A React-based monitoring interface served by FastAPI:

- **Live Monitor** — real-time score chart, stat cards, field accuracy bars, iteration log
- **Experiments** — click any iteration for full detail (mutation, target weakness, field accuracy)
- **Transcripts** — sparkline charts showing each transcript's score trend over iterations
- **Prompts** — side-by-side comparison of any two prompt versions
- **Memory** — learned skills, anti-patterns, field difficulty, mutation category performance

---

## Evaluation Dataset

20 realistic pharmacy call transcripts covering every scenario a medication locating service encounters:

| # | Scenario |
|---|----------|
| 1 | Brand medication clearly in stock with quantity |
| 2 | Medication clearly out of stock |
| 3 | Generic offered instead of brand name |
| 4 | Medication in stock but very limited quantity |
| 5 | Pharmacist puts caller on hold, then answers |
| 6 | Pharmacist transfers to another department |
| 7 | Pharmacist asks for prescription details first (controlled substance) |
| 8 | Medication in stock but requires prescription transfer |
| 9 | Multiple dosages discussed in one call |
| 10 | Pharmacist says they can order it (not currently in stock) |
| 11 | Background noise and unclear audio artifacts |
| 12 | Pharmacist gives a vague, non-committal answer |
| 13 | Controlled substance — pharmacist is cautious |
| 14 | Pharmacist recommends calling back later (too busy) |
| 15 | Medication available at a different location |
| 16 | Insurance question mixed into the stock check |
| 17 | Pharmacist speaks fast with abbreviated language |
| 18 | Multiple medications asked about in one call |
| 19 | Out of stock expressed with indirect polite language |
| 20 | Very short call — yes/no with minimal context |

### Scoring

Each extraction is scored on 7 fields with weighted accuracy:

| Field | Weight | Why |
|-------|--------|-----|
| `medication` | 1.0 | Must identify the correct drug |
| `dosage` | 1.0 | Must get the right strength |
| `in_stock` | **2.0** | **The core answer — most important for patients** |
| `generic_available` | 1.0 | Affects patient options and cost |
| `generic_name` | 1.0 | Needed for prescription matching |
| `quantity` | 1.0 | Tells patient if supply is sufficient |
| `notes` | 0.5 | Helpful but subjective |

Smart normalization handles real-world messiness: "20 milligram" matches "20mg", boolean strings match bools, quantities allow ±10% tolerance.

---

## Quick Start

### Prerequisites

- Python 3.11+
- A free Gemini API key from [ai.google.dev](https://ai.google.dev)

### Install

```bash
git clone https://github.com/YOUR_USERNAME/autoresearch-loop.git
cd autoresearch-loop
pip install -r requirements.txt
```

### Configure

Create a `.env` file:

```
GEMINI_API_KEY=your-gemini-api-key-here
```

### Run

```bash
# Test with mock agents (no API calls)
python run.py --mock --max-iterations 5

# Real run (5 iterations, ~8 min)
python run.py --max-iterations 5 --reset

# Full overnight run (30 iterations, ~43 min)
python run.py --max-iterations 30

# View dashboard
python api/server.py
# Open http://localhost:8000
```

## How It Fits Into Production

In a real deployment at a company like Medfinder, this system runs **offline** — never touching live patient calls:

```
DAYTIME:   Voice agents handle patient requests using production prompt v47
           Every call transcript is saved to logs

MIDNIGHT:  AutoResearch loop triggers automatically
           Pulls production prompt v47 as seed
           Pulls recent transcripts as evaluation data
           Runs 30 iterations → discovers prompt v48

MORNING:   Engineer reviews the candidate prompt
           Checks mutation history, validates on held-out data
           Approves → one-click deploy
           All voice agents now use v48

TONIGHT:   Loop starts from v48, tries to find v49
           Cycle repeats every night
```

The loop never deploys automatically — a human reviews and approves. The system does the research; the engineer makes the decision.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.12 |
| LLM | Google Gemini 2.0 Flash (free tier) |
| LLM Client | OpenAI SDK (Gemini's OpenAI-compatible endpoint) |
| Database | SQLite (experiment logging, memory persistence) |
| Dashboard Backend | FastAPI + Uvicorn |
| Dashboard Frontend | React 18 (via CDN, no build step) |
| Deployment | Google Cloud Run + Cloud Scheduler |
| CI/CD | GitHub Actions |
| Containerization | Docker |

---

## Rate Limit Safety

```
Gemini Free Tier:     1,500 requests/day, 15 requests/min, 1M tokens/min
30-iteration run:     650 total requests (~43 min)
Safety mechanism:     4-second delay between API calls (15 RPM max)
Daily headroom:       850 unused requests
```

---

## Author

**Manohar Mata**
Built for the Medfinder Agentic Engineer application — demonstrating the auto-research loop pattern for autonomous prompt optimization.