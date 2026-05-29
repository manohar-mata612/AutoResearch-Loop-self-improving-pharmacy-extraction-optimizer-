"""
Orchestrator — The Loop Controller
Wires together: Mutator → Runner → Evaluator → Gatekeeper → Logger → Memory

This is the main engine. It:
1. Loads the seed prompt and evaluation dataset
2. Runs the baseline score
3. Enters the loop:
   a. Mutator proposes a mutation (with memory context)
   b. Runner tests it against all transcripts
   c. Evaluator scores the results
   d. Gatekeeper decides keep/revert
   e. Logger records everything
   f. Memory updates all stores
   g. Check stopping conditions
4. Saves the best prompt and generates results

No LLM calls happen here — the Orchestrator just coordinates.
"""

import json
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    EVAL_DATASET_PATH, SEED_PROMPT_PATH, BEST_PROMPT_PATH,
    RESULTS_DIR, MODEL_MUTATOR, MODEL_RUNNER,
    MAX_ITERATIONS, TIME_LIMIT_SECONDS, PLATEAU_THRESHOLD, SCORE_TARGET,
)
from agents.mutator import MutatorAgent, MockMutatorAgent
from agents.runner import RunnerAgent, MockRunnerAgent
from agents.evaluator import evaluate_batch
from agents.memory import MemoryStore
from core.gatekeeper import Gatekeeper
from core.logger import Logger


class Orchestrator:
    def __init__(self, use_mock=False, max_iterations=None, time_limit=None,
                 plateau_threshold=None, score_target=None):
        """Initialize the Orchestrator.

        Args:
            use_mock: bool — use mock agents (no API calls, for testing)
            max_iterations: int — override config max iterations
            time_limit: int — override config time limit (seconds)
            plateau_threshold: int — override config plateau threshold
            score_target: float — override config score target
        """
        # Agents
        if use_mock:
            self.mutator = MockMutatorAgent()
            self.runner = MockRunnerAgent()
        else:
            self.mutator = MutatorAgent()
            self.runner = RunnerAgent()

        # Core components
        self.memory = MemoryStore()
        self.gatekeeper = Gatekeeper(
            max_iterations=max_iterations or MAX_ITERATIONS,
            time_limit=time_limit or TIME_LIMIT_SECONDS,
            plateau_threshold=plateau_threshold or PLATEAU_THRESHOLD,
            score_target=score_target or SCORE_TARGET,
        )
        self.logger = Logger()

        # State
        self.dataset = None
        self.current_best_prompt = None
        self.current_best_score = 0.0
        self.start_score = 0.0
        self.iteration = 0
        self.kept_count = 0
        self.reverted_count = 0
        self.run_id = None

    # ─── Setup ──────────────────────────────────────────────────

    def load_dataset(self, path=None):
        """Load the evaluation dataset."""
        path = path or EVAL_DATASET_PATH
        with open(path) as f:
            self.dataset = json.load(f)
        return len(self.dataset)

    def load_seed_prompt(self, path=None):
        """Load the seed prompt."""
        path = path or SEED_PROMPT_PATH
        with open(path) as f:
            self.current_best_prompt = f.read().strip()
        return self.current_best_prompt

    # ─── Baseline ───────────────────────────────────────────────

    def run_baseline(self):
        """Run the seed prompt against the dataset to get baseline score.

        Returns:
            dict — full evaluation results
        """
        # Run extraction with seed prompt
        extractions = self.runner.run_batch(
            self.current_best_prompt,
            self.dataset,
            on_progress=self.logger.print_progress,
        )
        self.logger.clear_progress()

        # Evaluate
        eval_result = evaluate_batch(extractions, self.dataset)

        self.current_best_score = eval_result["overall_score"]
        self.start_score = eval_result["overall_score"]

        return eval_result

    # ─── Single Iteration ──────────────────────────────────────

    def run_iteration(self):
        """Run a single iteration of the loop.

        Returns:
            dict with:
              - iteration: int
              - score: float
              - best_score: float
              - score_delta: float
              - status: 'kept' or 'reverted'
              - mutation_description: str
              - target_weakness: str
              - duration_seconds: float
              - eval_result: full evaluation dict
        """
        self.iteration += 1
        iter_start = time.time()

        # ─── Step 1: MUTATE ─────────────────────────────────────
        # Build memory context for the Mutator
        memory_context = self.memory.build_mutator_context()

        # Get the last evaluation's failure analysis from memory
        short_term = self.memory.get_short_term()

        # Propose a mutation
        mutation = self.mutator.propose_mutation(
            current_prompt=self.current_best_prompt,
            experiment_history=short_term,
            failure_analysis=self._last_failure_analysis,
            memory_context=memory_context,
        )

        new_prompt = mutation["new_prompt"]
        mutation_description = mutation.get("mutation_description", "No description")
        target_weakness = mutation.get("target_weakness", "Unknown")

        # ─── Step 2: RUN ────────────────────────────────────────
        extractions = self.runner.run_batch(
            new_prompt,
            self.dataset,
            on_progress=self.logger.print_progress,
        )
        self.logger.clear_progress()

        # ─── Step 3: EVALUATE ───────────────────────────────────
        eval_result = evaluate_batch(extractions, self.dataset)
        new_score = eval_result["overall_score"]

        # ─── Step 4: DECIDE ─────────────────────────────────────
        decision = self.gatekeeper.decide(new_score, self.current_best_score)
        status = "kept" if decision["action"] == "keep" else "reverted"
        score_delta = decision["score_delta"]

        if status == "kept":
            self.current_best_prompt = new_prompt
            self.current_best_score = new_score
            self.kept_count += 1
        else:
            self.reverted_count += 1

        # Store failure analysis for next iteration's Mutator
        self._last_failure_analysis = eval_result["failure_analysis"]

        duration = time.time() - iter_start

        # ─── Step 5: LOG ────────────────────────────────────────
        self.logger.log_iteration(
            iteration=self.iteration,
            prompt_text=new_prompt,
            mutation_description=mutation_description,
            target_weakness=target_weakness,
            score=new_score,
            best_score=self.current_best_score,
            score_delta=score_delta,
            status=status,
            per_transcript=eval_result["per_transcript"],
            failure_analysis=eval_result["failure_analysis"],
            field_accuracy=eval_result["field_accuracy"],
            run_metadata=eval_result.get("run_metadata", {}),
            duration_seconds=duration,
        )

        # Print iteration result
        self.logger.print_iteration(
            self.iteration, new_score, score_delta,
            status, mutation_description, duration,
        )

        # ─── Step 6: UPDATE MEMORY ──────────────────────────────
        self.memory.update_after_iteration(
            iteration=self.iteration,
            score=new_score,
            best_score=self.current_best_score,
            score_delta=score_delta,
            status=status,
            mutation_description=mutation_description,
            failure_analysis=eval_result["failure_analysis"],
            field_accuracy=eval_result["field_accuracy"],
            prompt_snippet=new_prompt[:200],
            per_transcript=eval_result["per_transcript"],
            run_metadata=eval_result.get("run_metadata", {}),
        )

        # Print memory stats every 5 iterations
        if self.iteration % 5 == 0:
            self.logger.print_memory_stats(self.memory.get_stats())

        return {
            "iteration": self.iteration,
            "score": new_score,
            "best_score": self.current_best_score,
            "score_delta": score_delta,
            "status": status,
            "mutation_description": mutation_description,
            "target_weakness": target_weakness,
            "duration_seconds": duration,
            "eval_result": eval_result,
        }

    # ─── Main Loop ──────────────────────────────────────────────

    def run(self):
        """Run the full AutoResearch loop.

        Returns:
            dict with final results summary
        """
        # ─── Setup ──────────────────────────────────────────────
        dataset_size = self.load_dataset()
        self.load_seed_prompt()
        self._last_failure_analysis = []

        # Ensure results directory exists
        os.makedirs(RESULTS_DIR, exist_ok=True)

        # Start logging
        self.run_id = self.logger.start_run(
            seed_prompt=self.current_best_prompt,
            model_mutator=MODEL_MUTATOR,
            model_runner=MODEL_RUNNER,
        )

        # Print header
        self.logger.print_header(
            MODEL_MUTATOR, MODEL_RUNNER, dataset_size,
            self.gatekeeper.max_iterations,
        )

        # ─── Baseline ──────────────────────────────────────────
        baseline_result = self.run_baseline()
        self._last_failure_analysis = baseline_result["failure_analysis"]
        self.logger.print_baseline(self.current_best_score)

        # Record baseline in memory
        self.memory.update_after_iteration(
            iteration=0,
            score=self.start_score,
            best_score=self.start_score,
            score_delta=0,
            status="baseline",
            mutation_description="Seed prompt (baseline)",
            failure_analysis=baseline_result["failure_analysis"],
            field_accuracy=baseline_result["field_accuracy"],
            per_transcript=baseline_result["per_transcript"],
            run_metadata=baseline_result.get("run_metadata", {}),
        )

        # Start timer
        self.gatekeeper.start_timer()
        stop_reason = None

        # ─── Loop ───────────────────────────────────────────────
        try:
            while True:
                # Check stopping conditions before iteration
                should_stop, reason = self.gatekeeper.should_stop(self.iteration)
                if should_stop:
                    stop_reason = reason
                    break

                # Check target score
                reached, reason = self.gatekeeper.check_target(self.current_best_score)
                if reached:
                    stop_reason = reason
                    break

                # Run one iteration
                try:
                    self.run_iteration()
                except Exception as e:
                    self.logger.print_error(self.iteration + 1, str(e))
                    # Don't stop on single iteration error — try again
                    # But if we get 3 consecutive errors, stop
                    if hasattr(self, '_consecutive_errors'):
                        self._consecutive_errors += 1
                    else:
                        self._consecutive_errors = 1

                    if self._consecutive_errors >= 3:
                        stop_reason = "error"
                        break
                    continue

                # Reset error counter on success
                self._consecutive_errors = 0

        except KeyboardInterrupt:
            stop_reason = "keyboard_interrupt"

        # ─── Wrap Up ────────────────────────────────────────────
        self.logger.print_stop_reason(stop_reason or "unknown")

        # Save best prompt
        self._save_best_prompt()

        # End logging
        self.logger.end_run(
            run_id=self.run_id,
            final_prompt=self.current_best_prompt,
            start_score=self.start_score,
            final_score=self.current_best_score,
            total_iterations=self.iteration,
            kept_count=self.kept_count,
            reverted_count=self.reverted_count,
        )

        # Print footer
        self.logger.print_footer(
            self.iteration, self.start_score, self.current_best_score,
            self.kept_count, self.reverted_count, BEST_PROMPT_PATH,
        )

        return {
            "start_score": self.start_score,
            "final_score": self.current_best_score,
            "improvement": self.current_best_score - self.start_score,
            "total_iterations": self.iteration,
            "kept_count": self.kept_count,
            "reverted_count": self.reverted_count,
            "stop_reason": stop_reason,
            "best_prompt": self.current_best_prompt,
            "best_prompt_path": BEST_PROMPT_PATH,
        }

    # ─── Helpers ────────────────────────────────────────────────

    def _save_best_prompt(self):
        """Save the best prompt to file."""
        os.makedirs(os.path.dirname(BEST_PROMPT_PATH), exist_ok=True)
        with open(BEST_PROMPT_PATH, "w") as f:
            f.write(self.current_best_prompt)

    def reset(self):
        """Reset everything for a fresh run."""
        self.current_best_prompt = None
        self.current_best_score = 0.0
        self.start_score = 0.0
        self.iteration = 0
        self.kept_count = 0
        self.reverted_count = 0
        self.run_id = None
        self._last_failure_analysis = []
        self._consecutive_errors = 0
        self.gatekeeper.reset()
        self.memory.reset()


# ─── Self-Test ──────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Orchestrator Self-Test (Mock Agents)")
    print("=" * 60)

    # Run with mock agents — no API calls
    orch = Orchestrator(
        use_mock=True,
        max_iterations=3,
        time_limit=300,
        plateau_threshold=5,
        score_target=0.99,
    )

    # Test 1: Load dataset
    print("\n--- Test 1: Load dataset ---")
    size = orch.load_dataset()
    assert size == 20
    print(f"  Loaded {size} transcripts")
    print("  ✅ Dataset loaded")

    # Test 2: Load seed prompt
    print("\n--- Test 2: Load seed prompt ---")
    prompt = orch.load_seed_prompt()
    assert "{transcript}" in prompt
    print(f"  Prompt length: {len(prompt)} chars")
    print("  ✅ Seed prompt loaded")

    # Test 3: Run baseline
    print("\n--- Test 3: Run baseline ---")
    baseline = orch.run_baseline()
    assert 0 <= baseline["overall_score"] <= 1
    print(f"  Baseline score: {baseline['overall_score']:.4f}")
    print(f"  Failures: {len(baseline['failure_analysis'])}")
    print("  ✅ Baseline works")

    # Test 4: Run single iteration
    print("\n--- Test 4: Single iteration ---")
    orch._last_failure_analysis = baseline["failure_analysis"]
    orch.gatekeeper.start_timer()
    result = orch.run_iteration()
    assert "score" in result
    assert "status" in result
    assert result["status"] in ("kept", "reverted")
    print(f"  Score: {result['score']:.4f}, Status: {result['status']}")
    print(f"  Mutation: {result['mutation_description']}")
    print("  ✅ Single iteration works")

    # Test 5: Full run (3 iterations with mock)
    print("\n--- Test 5: Full mock run ---")
    orch.reset()
    final = orch.run()
    assert final["total_iterations"] <= 3
    assert final["stop_reason"] is not None
    print(f"  Total iterations: {final['total_iterations']}")
    print(f"  Start: {final['start_score']:.4f} → Final: {final['final_score']:.4f}")
    print(f"  Kept: {final['kept_count']}, Reverted: {final['reverted_count']}")
    print(f"  Stop reason: {final['stop_reason']}")
    print(f"  Best prompt saved: {final['best_prompt_path']}")
    print("  ✅ Full run works")

    # Test 6: Verify saved files
    print("\n--- Test 6: Verify saved files ---")
    assert os.path.exists(BEST_PROMPT_PATH), "Best prompt not saved"
    with open(BEST_PROMPT_PATH) as f:
        saved = f.read()
    assert len(saved) > 0
    print(f"  Best prompt file: {len(saved)} chars")

    db_path = orch.logger.db_path
    assert os.path.exists(db_path), "Experiments DB not created"
    print(f"  Experiments DB: {db_path}")

    # Check logger queries work
    history = orch.logger.get_score_history()
    print(f"  Score history entries: {len(history)}")

    run_info = orch.logger.get_run_info()
    print(f"  Run status: {run_info['status']}")

    # Check memory stats
    mem_stats = orch.memory.get_stats()
    print(f"  Memory stats: {json.dumps(mem_stats)}")
    print("  ✅ All files saved correctly")

    print("\n" + "=" * 60)
    print("  All tests passed! ✅")
    print("=" * 60)