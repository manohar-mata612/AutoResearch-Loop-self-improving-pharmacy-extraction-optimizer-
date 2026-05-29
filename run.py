#!/usr/bin/env python3
"""
AutoResearch Loop — Entry Point

Usage:
    python run.py                          # Run with defaults
    python run.py --max-iterations 100     # Custom iteration limit
    python run.py --mock                   # Test with mock agents (no API)
    python run.py --time-limit 3600        # 1 hour time limit
    python run.py --reset                  # Clear previous results first

Environment:
    NVIDIA_API_KEY=nvapi-...               # Required for real runs
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.orchestrator import Orchestrator
from config import MAX_ITERATIONS, TIME_LIMIT_SECONDS, PLATEAU_THRESHOLD, SCORE_TARGET


def main():
    parser = argparse.ArgumentParser(
        description="AutoResearch Loop — Self-improving pharmacy extraction prompt optimizer"
    )
    parser.add_argument(
        "--max-iterations", type=int, default=MAX_ITERATIONS,
        help=f"Maximum loop iterations (default: {MAX_ITERATIONS})"
    )
    parser.add_argument(
        "--time-limit", type=int, default=TIME_LIMIT_SECONDS,
        help=f"Time limit in seconds (default: {TIME_LIMIT_SECONDS})"
    )
    parser.add_argument(
        "--plateau", type=int, default=PLATEAU_THRESHOLD,
        help=f"Stop after N iterations with no improvement (default: {PLATEAU_THRESHOLD})"
    )
    parser.add_argument(
        "--target", type=float, default=SCORE_TARGET,
        help=f"Target score to stop at (default: {SCORE_TARGET})"
    )
    parser.add_argument(
        "--mock", action="store_true",
        help="Use mock agents (no API calls, for testing)"
    )
    parser.add_argument(
        "--reset", action="store_true",
        help="Clear previous results before running"
    )

    args = parser.parse_args()

    # Check for API key (unless mock mode)
    if not args.mock:
        api_key = os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            print("\n  ⚠️  GEMINI_API_KEY not set!")
            print("  Get your free key at: https://ai.google.dev")
            print("  Then add to .env: GEMINI_API_KEY=your-key-here")
            print("  Or use --mock to test without API calls.\n")
            sys.exit(1)

    # Create orchestrator
    orch = Orchestrator(
        use_mock=args.mock,
        max_iterations=args.max_iterations,
        time_limit=args.time_limit,
        plateau_threshold=args.plateau,
        score_target=args.target,
    )

    # Reset if requested
    if args.reset:
        orch.reset()
        print("  ♻️  Previous results cleared.\n")

    # Run the loop
    result = orch.run()

    # Exit code: 0 if improved, 1 if no improvement
    sys.exit(0 if result["improvement"] > 0 else 1)


if __name__ == "__main__":
    main()