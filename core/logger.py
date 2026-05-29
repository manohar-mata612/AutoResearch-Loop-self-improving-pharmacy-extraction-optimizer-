"""
Logger — The Record Keeper
Handles two responsibilities:

1. SQLite Logging:  Persists every iteration's data to experiments.db
2. Terminal Output:  Prints real-time progress with colors and formatting

The Orchestrator calls the Logger after each iteration.
The Dashboard API reads from the same SQLite database.
"""

import json
import sqlite3
import time
import sys
import os
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EXPERIMENTS_DB_PATH, RESULTS_DIR


class Logger:
    def __init__(self, db_path=None):
        self.db_path = db_path or EXPERIMENTS_DB_PATH
        self.start_time = None
        self._init_tables()

    def _init_tables(self):
        """Create experiment tables if they don't exist."""
        # Ensure results directory exists
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Main experiment log — one row per iteration
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS iterations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                iteration INTEGER NOT NULL UNIQUE,
                prompt_text TEXT NOT NULL,
                mutation_description TEXT,
                target_weakness TEXT,
                score REAL NOT NULL,
                best_score REAL NOT NULL,
                score_delta REAL,
                status TEXT NOT NULL,
                per_transcript_scores TEXT,
                failure_analysis TEXT,
                field_accuracy TEXT,
                run_metadata TEXT,
                duration_seconds REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Run metadata — tracks the overall loop run
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS run_info (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                start_time TIMESTAMP,
                end_time TIMESTAMP,
                seed_prompt TEXT,
                final_prompt TEXT,
                start_score REAL,
                final_score REAL,
                total_iterations INTEGER,
                kept_count INTEGER,
                reverted_count INTEGER,
                model_mutator TEXT,
                model_runner TEXT,
                status TEXT DEFAULT 'running'
            )
        """)

        conn.commit()
        conn.close()

    # ─── Run Lifecycle ──────────────────────────────────────────

    def start_run(self, seed_prompt, model_mutator, model_runner):
        """Log the start of a new loop run."""
        self.start_time = time.time()

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            "INSERT INTO run_info "
            "(start_time, seed_prompt, model_mutator, model_runner, status) "
            "VALUES (?, ?, ?, ?, 'running')",
            (datetime.now().isoformat(), seed_prompt, model_mutator, model_runner)
        )

        run_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return run_id

    def end_run(self, run_id, final_prompt, start_score, final_score,
                total_iterations, kept_count, reverted_count):
        """Log the end of a loop run."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            "UPDATE run_info SET "
            "end_time = ?, final_prompt = ?, start_score = ?, "
            "final_score = ?, total_iterations = ?, kept_count = ?, "
            "reverted_count = ?, status = 'completed' "
            "WHERE id = ?",
            (
                datetime.now().isoformat(), final_prompt, start_score,
                final_score, total_iterations, kept_count, reverted_count,
                run_id,
            )
        )

        conn.commit()
        conn.close()

    # ─── Iteration Logging ──────────────────────────────────────

    def log_iteration(self, iteration, prompt_text, mutation_description,
                      target_weakness, score, best_score, score_delta,
                      status, per_transcript, failure_analysis,
                      field_accuracy, run_metadata, duration_seconds):
        """Log a single iteration to SQLite.

        Args:
            iteration: int — iteration number
            prompt_text: str — the prompt that was tested
            mutation_description: str — what the Mutator changed
            target_weakness: str — what the Mutator was targeting
            score: float — this iteration's score
            best_score: float — best score so far
            score_delta: float — change from previous best
            status: str — 'kept' or 'reverted'
            per_transcript: list — per-transcript scores
            failure_analysis: list — failing transcripts
            field_accuracy: dict — per-field accuracy
            run_metadata: dict — runner execution stats
            duration_seconds: float — how long this iteration took
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Serialize per-transcript scores (just id + score, not full details)
        transcript_scores = [
            {"id": r["transcript_id"], "score": r["score"]}
            for r in per_transcript
        ]

        cursor.execute(
            "INSERT OR REPLACE INTO iterations "
            "(iteration, prompt_text, mutation_description, target_weakness, "
            "score, best_score, score_delta, status, per_transcript_scores, "
            "failure_analysis, field_accuracy, run_metadata, duration_seconds) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                iteration,
                prompt_text,
                mutation_description,
                target_weakness,
                score,
                best_score,
                score_delta,
                status,
                json.dumps(transcript_scores),
                json.dumps(failure_analysis),
                json.dumps(field_accuracy),
                json.dumps(run_metadata),
                duration_seconds,
            )
        )

        conn.commit()
        conn.close()

    # ─── Query Methods (for Dashboard API) ──────────────────────

    def get_all_iterations(self):
        """Get all logged iterations."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute(
            "SELECT iteration, mutation_description, target_weakness, "
            "score, best_score, score_delta, status, field_accuracy, "
            "run_metadata, duration_seconds, timestamp "
            "FROM iterations ORDER BY iteration ASC"
        )

        rows = [dict(row) for row in cursor.fetchall()]

        # Parse JSON fields
        for row in rows:
            row["field_accuracy"] = json.loads(row["field_accuracy"]) if row["field_accuracy"] else {}
            row["run_metadata"] = json.loads(row["run_metadata"]) if row["run_metadata"] else {}

        conn.close()
        return rows

    def get_iteration_detail(self, iteration):
        """Get full detail for a single iteration."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute(
            "SELECT * FROM iterations WHERE iteration = ?", (iteration,)
        )

        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        result = dict(row)
        for json_field in ["per_transcript_scores", "failure_analysis",
                           "field_accuracy", "run_metadata"]:
            if result.get(json_field):
                result[json_field] = json.loads(result[json_field])

        return result

    def get_prompt_at_iteration(self, iteration):
        """Get the prompt text at a specific iteration."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            "SELECT prompt_text FROM iterations WHERE iteration = ?",
            (iteration,)
        )

        row = cursor.fetchone()
        conn.close()

        return row[0] if row else None

    def get_run_info(self):
        """Get the latest run info."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute(
            "SELECT * FROM run_info ORDER BY id DESC LIMIT 1"
        )

        row = cursor.fetchone()
        conn.close()

        return dict(row) if row else None

    def get_score_history(self):
        """Get just iteration numbers and scores (for charting)."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            "SELECT iteration, score, best_score, status "
            "FROM iterations ORDER BY iteration ASC"
        )

        history = [
            {
                "iteration": row[0],
                "score": row[1],
                "best_score": row[2],
                "status": row[3],
            }
            for row in cursor.fetchall()
        ]

        conn.close()
        return history

    # ─── Terminal Output ────────────────────────────────────────

    def print_header(self, model_mutator, model_runner, dataset_size,
                     max_iterations):
        """Print the loop header banner."""
        self.start_time = time.time()
        print()
        print("╔" + "═" * 62 + "╗")
        print("║" + "  AutoResearch Loop — Pharmacy Extraction".center(62) + "║")
        print("║" + f"  Mutator: {model_mutator}".center(62) + "║")
        print("║" + f"  Runner:  {model_runner}".center(62) + "║")
        print("║" + f"  Dataset: {dataset_size} transcripts".center(62) + "║")
        print("║" + f"  Max iterations: {max_iterations}".center(62) + "║")
        print("╚" + "═" * 62 + "╝")
        print()

    def print_baseline(self, score):
        """Print the baseline score."""
        print(f"  Baseline | Score: {score:.4f} | Seed prompt loaded")
        print("  " + "─" * 58)

    def print_iteration(self, iteration, score, score_delta, status,
                        mutation_description, duration_seconds):
        """Print a single iteration result line."""
        # Status emoji and color
        if status == "kept":
            status_str = "KEPT ✅"
            delta_str = f"+{score_delta:.4f}" if score_delta > 0 else f"{score_delta:.4f}"
        else:
            status_str = "REVERTED ❌"
            delta_str = f"{score_delta:+.4f}"

        # Truncate mutation description
        desc = mutation_description[:45] + "..." if len(mutation_description) > 48 else mutation_description

        print(
            f"  Iter {iteration:3d} | "
            f"Score: {score:.4f} ({delta_str}) | "
            f"{status_str} | "
            f"\"{desc}\" | "
            f"{duration_seconds:.0f}s"
        )

    def print_progress(self, index, total, transcript_id):
        """Print transcript processing progress (inline overwrite)."""
        sys.stdout.write(
            f"\r    Processing {index + 1}/{total}: {transcript_id}...   "
        )
        sys.stdout.flush()

    def clear_progress(self):
        """Clear the progress line."""
        sys.stdout.write("\r" + " " * 60 + "\r")
        sys.stdout.flush()

    def print_memory_stats(self, memory_stats):
        """Print memory system stats periodically."""
        print(
            f"    Memory: {memory_stats['active_skills']} skills, "
            f"{memory_stats['anti_patterns']} anti-patterns, "
            f"{memory_stats['insights']} insights"
        )

    def print_footer(self, total_iterations, start_score, final_score,
                     kept_count, reverted_count, best_prompt_path):
        """Print the loop completion footer."""
        elapsed = time.time() - self.start_time if self.start_time else 0
        minutes = int(elapsed // 60)
        seconds = int(elapsed % 60)

        improvement = final_score - start_score

        print()
        print("═" * 64)
        print("  LOOP COMPLETE")
        print(f"    Iterations:    {total_iterations}")
        print(f"    Duration:      {minutes}m {seconds}s")
        print(f"    Start score:   {start_score:.4f}")
        print(f"    Final score:   {final_score:.4f} ({improvement:+.4f} improvement)")
        print(f"    Improvements:  {kept_count} kept / {reverted_count} reverted")
        print(f"    Best prompt:   saved to {best_prompt_path}")
        print(f"    Full log:      saved to {self.db_path}")
        print("═" * 64)
        print()

    def print_stop_reason(self, reason):
        """Print why the loop stopped."""
        reasons = {
            "max_iterations": "Maximum iterations reached",
            "time_limit": "Time limit reached",
            "plateau": "Score plateau — no improvement for too long",
            "target_reached": "Target score reached!",
            "keyboard_interrupt": "Stopped by user (Ctrl+C)",
            "error": "Stopped due to error",
        }
        msg = reasons.get(reason, reason)
        print(f"\n  ⏹  Stopping: {msg}")

    def print_error(self, iteration, error_message):
        """Print an error during iteration."""
        print(f"  Iter {iteration:3d} | ⚠️  ERROR: {error_message}")


# ─── Self-Test ──────────────────────────────────────────────────
if __name__ == "__main__":
    import tempfile

    print("=" * 60)
    print("  Logger Self-Test")
    print("=" * 60)

    # Use temp database
    tmp_dir = tempfile.mkdtemp()
    tmp_db = os.path.join(tmp_dir, "test_experiments.db")
    logger = Logger(db_path=tmp_db)

    # Test 1: Start run
    print("\n--- Test 1: Start run ---")
    run_id = logger.start_run(
        seed_prompt="Test seed prompt {transcript}",
        model_mutator="mistralai/mistral-nemotron",
        model_runner="mistralai/mistral-nemotron",
    )
    assert run_id is not None
    print(f"  Run ID: {run_id}")
    print("  ✅ Run started")

    # Test 2: Log iterations
    print("\n--- Test 2: Log iterations ---")
    for i in range(1, 6):
        score = 0.35 + i * 0.05
        status = "kept" if i % 2 == 1 else "reverted"
        logger.log_iteration(
            iteration=i,
            prompt_text=f"Prompt version {i} {{transcript}}",
            mutation_description=f"Mutation {i}: test change",
            target_weakness="test weakness",
            score=score,
            best_score=max(0.35 + j * 0.05 for j in range(1, i + 1) if j % 2 == 1) if i > 0 else score,
            score_delta=0.05 if status == "kept" else -0.02,
            status=status,
            per_transcript=[
                {"transcript_id": f"t{j}", "score": score + (j * 0.01)}
                for j in range(1, 4)
            ],
            failure_analysis=[
                {"transcript_id": "t1", "scenario": "test", "score": 0.5,
                 "failed_fields": [{"field": "medication", "expected": "A", "got": "B", "detail": "wrong"}]}
            ],
            field_accuracy={"medication": 0.9, "dosage": 0.85},
            run_metadata={"total_duration_ms": 5000, "total_tokens": 1200},
            duration_seconds=42.5,
        )
    print(f"  Logged 5 iterations")
    print("  ✅ Iteration logging works")

    # Test 3: Query iterations
    print("\n--- Test 3: Query iterations ---")
    all_iters = logger.get_all_iterations()
    assert len(all_iters) == 5
    print(f"  Retrieved: {len(all_iters)} iterations")
    print(f"  First: iter {all_iters[0]['iteration']}, score {all_iters[0]['score']}")
    print(f"  Last:  iter {all_iters[-1]['iteration']}, score {all_iters[-1]['score']}")
    print("  ✅ Query works")

    # Test 4: Get iteration detail
    print("\n--- Test 4: Iteration detail ---")
    detail = logger.get_iteration_detail(3)
    assert detail is not None
    assert detail["iteration"] == 3
    assert isinstance(detail["failure_analysis"], list)
    print(f"  Iter 3 detail: score={detail['score']}, status={detail['status']}")
    print("  ✅ Detail query works")

    # Test 5: Score history
    print("\n--- Test 5: Score history ---")
    history = logger.get_score_history()
    assert len(history) == 5
    print(f"  History: {[(h['iteration'], h['score']) for h in history]}")
    print("  ✅ Score history works")

    # Test 6: Get prompt at iteration
    print("\n--- Test 6: Prompt at iteration ---")
    prompt = logger.get_prompt_at_iteration(2)
    assert prompt is not None
    assert "{transcript}" in prompt
    print(f"  Prompt at iter 2: {prompt[:50]}...")
    print("  ✅ Prompt retrieval works")

    # Test 7: End run
    print("\n--- Test 7: End run ---")
    logger.end_run(
        run_id=run_id,
        final_prompt="Final prompt {transcript}",
        start_score=0.35,
        final_score=0.60,
        total_iterations=5,
        kept_count=3,
        reverted_count=2,
    )
    run_info = logger.get_run_info()
    assert run_info["status"] == "completed"
    assert run_info["final_score"] == 0.60
    print(f"  Run status: {run_info['status']}")
    print(f"  Final score: {run_info['final_score']}")
    print("  ✅ Run completed")

    # Test 8: Terminal output (visual check)
    print("\n--- Test 8: Terminal output ---")
    logger.print_header("mistral-nemotron", "mistral-nemotron", 20, 50)
    logger.print_baseline(0.35)
    logger.print_iteration(1, 0.40, 0.05, "kept", "Added field list", 38)
    logger.print_iteration(2, 0.38, -0.02, "reverted", "Tried few-shot examples", 45)
    logger.print_iteration(3, 0.45, 0.05, "kept", "Added generic medication handling rules for detection", 41)
    logger.print_memory_stats({"active_skills": 2, "anti_patterns": 1, "insights": 3})
    logger.print_stop_reason("max_iterations")
    logger.print_footer(3, 0.35, 0.45, 2, 1, "results/best_prompt.txt")
    print("  ✅ Terminal output works (check visually above)")

    # Cleanup
    os.remove(tmp_db)

    print("\n" + "=" * 60)
    print("  All tests passed! ✅")
    print("=" * 60)