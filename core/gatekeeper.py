"""
Gatekeeper — The Decision Maker
Two responsibilities:

1. Keep/Revert:  Compare new score to current best and decide
2. Stop Check:   Determine if the loop should stop (max iterations,
                 time limit, plateau, target reached)

Pure Python logic — no LLM, no database, no side effects.
The Orchestrator calls the Gatekeeper and acts on its decisions.
"""

import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    MAX_ITERATIONS, TIME_LIMIT_SECONDS,
    PLATEAU_THRESHOLD, SCORE_TARGET,
)


class Gatekeeper:
    def __init__(self, max_iterations=None, time_limit=None,
                 plateau_threshold=None, score_target=None):
        self.max_iterations = max_iterations or MAX_ITERATIONS
        self.time_limit = time_limit or TIME_LIMIT_SECONDS
        self.plateau_threshold = plateau_threshold or PLATEAU_THRESHOLD
        self.score_target = score_target or SCORE_TARGET

        self.plateau_counter = 0
        self.start_time = None

    def start_timer(self):
        """Start the elapsed time tracker."""
        self.start_time = time.time()

    def elapsed_seconds(self):
        """Get elapsed time since start."""
        if self.start_time is None:
            return 0
        return time.time() - self.start_time

    # ─── Keep/Revert Decision ───────────────────────────────────

    def decide(self, new_score, current_best_score):
        """Decide whether to keep or revert the new prompt.

        Args:
            new_score: float — score of the proposed prompt
            current_best_score: float — score of the current champion

        Returns:
            dict with:
              - action: 'keep' or 'revert'
              - score_delta: float — difference from best
              - reason: str — why this decision was made
        """
        score_delta = new_score - current_best_score

        # Strict improvement required — ties go to the incumbent
        # This prevents prompt drift (changing without improving)
        if new_score > current_best_score:
            self.plateau_counter = 0
            return {
                "action": "keep",
                "score_delta": round(score_delta, 6),
                "reason": f"Score improved by {score_delta:+.4f}",
            }
        else:
            self.plateau_counter += 1
            if score_delta == 0:
                reason = "No improvement (tie goes to incumbent)"
            else:
                reason = f"Score decreased by {score_delta:.4f}"
            return {
                "action": "revert",
                "score_delta": round(score_delta, 6),
                "reason": reason,
            }

    # ─── Stopping Conditions ────────────────────────────────────

    def should_stop(self, iteration):
        """Check if the loop should stop.

        Args:
            iteration: int — current iteration number

        Returns:
            tuple (should_stop: bool, reason: str or None)
        """
        # Check max iterations
        if iteration >= self.max_iterations:
            return True, "max_iterations"

        # Check time limit
        if self.start_time and self.elapsed_seconds() >= self.time_limit:
            return True, "time_limit"

        # Check plateau
        if self.plateau_counter >= self.plateau_threshold:
            return True, "plateau"

        return False, None

    def check_target(self, score):
        """Check if the target score has been reached.

        Args:
            score: float — current best score

        Returns:
            tuple (reached: bool, reason: str or None)
        """
        if score >= self.score_target:
            return True, "target_reached"
        return False, None

    # ─── State ──────────────────────────────────────────────────

    def get_state(self):
        """Get the current gatekeeper state."""
        return {
            "plateau_counter": self.plateau_counter,
            "elapsed_seconds": round(self.elapsed_seconds(), 1),
            "max_iterations": self.max_iterations,
            "time_limit": self.time_limit,
            "plateau_threshold": self.plateau_threshold,
            "score_target": self.score_target,
        }

    def reset(self):
        """Reset state for a new run."""
        self.plateau_counter = 0
        self.start_time = None


# ─── Self-Test ──────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Gatekeeper Self-Test")
    print("=" * 60)

    gk = Gatekeeper(
        max_iterations=10,
        time_limit=5,
        plateau_threshold=3,
        score_target=0.95,
    )

    # Test 1: Keep on improvement
    print("\n--- Test 1: Keep on improvement ---")
    result = gk.decide(new_score=0.50, current_best_score=0.45)
    assert result["action"] == "keep"
    assert result["score_delta"] > 0
    assert gk.plateau_counter == 0
    print(f"  Action: {result['action']}, delta: {result['score_delta']}")
    print("  ✅ Keeps on improvement")

    # Test 2: Revert on decrease
    print("\n--- Test 2: Revert on decrease ---")
    result = gk.decide(new_score=0.42, current_best_score=0.50)
    assert result["action"] == "revert"
    assert result["score_delta"] < 0
    assert gk.plateau_counter == 1
    print(f"  Action: {result['action']}, delta: {result['score_delta']}")
    print("  ✅ Reverts on decrease")

    # Test 3: Revert on tie (no drift)
    print("\n--- Test 3: Revert on tie ---")
    result = gk.decide(new_score=0.50, current_best_score=0.50)
    assert result["action"] == "revert"
    assert result["score_delta"] == 0
    assert gk.plateau_counter == 2
    print(f"  Action: {result['action']}, reason: {result['reason']}")
    print("  ✅ Ties go to incumbent (prevents drift)")

    # Test 4: Plateau resets on improvement
    print("\n--- Test 4: Plateau reset ---")
    result = gk.decide(new_score=0.55, current_best_score=0.50)
    assert result["action"] == "keep"
    assert gk.plateau_counter == 0
    print(f"  Plateau counter after keep: {gk.plateau_counter}")
    print("  ✅ Plateau counter resets")

    # Test 5: Max iterations stop
    print("\n--- Test 5: Max iterations ---")
    gk.reset()
    stop, reason = gk.should_stop(iteration=10)
    assert stop is True and reason == "max_iterations"
    stop, reason = gk.should_stop(iteration=5)
    assert stop is False
    print("  ✅ Max iterations works")

    # Test 6: Plateau stop
    print("\n--- Test 6: Plateau stop ---")
    gk.reset()
    gk.decide(0.40, 0.50)
    gk.decide(0.45, 0.50)
    gk.decide(0.48, 0.50)
    stop, reason = gk.should_stop(iteration=5)
    assert stop is True and reason == "plateau"
    print(f"  After 3 reverts: stop={stop}, reason={reason}")
    print("  ✅ Plateau detection works")

    # Test 7: Time limit stop
    print("\n--- Test 7: Time limit ---")
    gk.reset()
    gk.start_timer()
    stop, _ = gk.should_stop(iteration=1)
    assert stop is False
    gk.start_time = time.time() - 10  # Pretend 10s passed
    stop, reason = gk.should_stop(iteration=1)
    assert stop is True and reason == "time_limit"
    print(f"  After 10s (limit 5s): stop={stop}, reason={reason}")
    print("  ✅ Time limit works")

    # Test 8: Target score
    print("\n--- Test 8: Target score ---")
    reached, _ = gk.check_target(score=0.90)
    assert reached is False
    reached, reason = gk.check_target(score=0.96)
    assert reached is True and reason == "target_reached"
    print("  ✅ Target check works")

    # Test 9: State
    print("\n--- Test 9: State ---")
    state = gk.get_state()
    assert "plateau_counter" in state
    print(f"  {state}")
    print("  ✅ State works")

    print("\n" + "=" * 60)
    print("  All tests passed! ✅")
    print("=" * 60)