"""
Memory Store — The Brain
Manages 4 types of memory that make the Mutator smarter over time:

1. Short-Term Memory:  Last N experiment results (sliding window)
2. Long-Term Memory:   Patterns discovered across ALL iterations
3. Skills Library:     Proven strategies auto-learned from successes
4. Anti-Patterns:      Things that failed — don't repeat them

All memory is stored in SQLite alongside the experiment log.
"""

import json
import sqlite3
import sys
import os
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EXPERIMENTS_DB_PATH, EXTRACTION_FIELDS


class MemoryStore:
    def __init__(self, db_path=None):
        self.db_path = db_path or EXPERIMENTS_DB_PATH
        self._init_tables()

        # Short-term memory (in-memory, not persisted separately)
        self.short_term = []          # Last N experiments
        self.short_term_window = 10   # How many to keep

    def _init_tables(self):
        """Create memory tables if they don't exist."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Skills table — proven strategies learned from successful mutations
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS skills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                trigger_condition TEXT NOT NULL,
                strategy TEXT NOT NULL,
                prompt_snippet TEXT,
                discovered_at_iteration INTEGER,
                score_delta REAL,
                fields_improved TEXT,
                times_reused INTEGER DEFAULT 0,
                times_succeeded INTEGER DEFAULT 0,
                active INTEGER DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Anti-patterns table — things that failed
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS anti_patterns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                description TEXT NOT NULL,
                category TEXT,
                failed_iterations TEXT,
                times_failed INTEGER DEFAULT 1,
                severity TEXT DEFAULT 'mild',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Long-term insights table — discovered patterns
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS insights (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                insight_type TEXT NOT NULL,
                content TEXT NOT NULL,
                evidence TEXT,
                last_updated_iteration INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Transcript score history — tracks how each transcript performs over time
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS transcript_scores (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transcript_id TEXT NOT NULL,
                iteration INTEGER NOT NULL,
                score REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Runner metadata — tracks execution stats per iteration
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS runner_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                iteration INTEGER NOT NULL,
                total_duration_ms INTEGER,
                avg_duration_ms INTEGER,
                total_tokens INTEGER,
                total_retries INTEGER,
                parse_errors INTEGER,
                error_transcripts TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()
        conn.close()

    # ─── Short-Term Memory ──────────────────────────────────────

    def add_short_term(self, experiment):
        """Add an experiment to short-term memory.

        Args:
            experiment: dict with iteration, score, status,
                        mutation_description, failure_analysis
        """
        self.short_term.append(experiment)
        # Sliding window — keep only last N
        if len(self.short_term) > self.short_term_window:
            self.short_term = self.short_term[-self.short_term_window:]

    def get_short_term(self):
        """Get recent experiment history."""
        return list(self.short_term)

    # ─── Skills Library ─────────────────────────────────────────

    def learn_skill(self, mutation_description, score_delta, iteration,
                    fields_improved, prompt_snippet=None):
        """Auto-create a skill from a successful mutation.

        Only creates a skill if the improvement was significant (delta > 0.02).
        """
        if score_delta < 0.02:
            return None  # Not significant enough to be a skill

        # Generate a name from the mutation description
        name = mutation_description[:80]

        # Determine trigger condition from fields improved
        if fields_improved:
            trigger = f"When {', '.join(fields_improved)} fields are underperforming"
        else:
            trigger = "General extraction accuracy is low"

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Check if a similar skill already exists (avoid duplicates)
        cursor.execute(
            "SELECT id, times_reused, times_succeeded FROM skills WHERE name = ?",
            (name,)
        )
        existing = cursor.fetchone()

        if existing:
            # Update existing skill
            cursor.execute(
                "UPDATE skills SET times_reused = times_reused + 1, "
                "times_succeeded = times_succeeded + 1 WHERE id = ?",
                (existing[0],)
            )
            skill_id = existing[0]
        else:
            # Create new skill
            cursor.execute(
                "INSERT INTO skills (name, trigger_condition, strategy, "
                "prompt_snippet, discovered_at_iteration, score_delta, "
                "fields_improved) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    name,
                    trigger,
                    mutation_description,
                    prompt_snippet,
                    iteration,
                    score_delta,
                    json.dumps(fields_improved),
                ),
            )
            skill_id = cursor.lastrowid

        conn.commit()
        conn.close()
        return skill_id

    def get_skills(self, limit=5):
        """Get the most effective active skills.

        Returns skills sorted by success rate, then by score_delta.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT name, trigger_condition, strategy, prompt_snippet,
                   discovered_at_iteration, score_delta, fields_improved,
                   times_reused, times_succeeded
            FROM skills
            WHERE active = 1
            ORDER BY score_delta DESC, times_succeeded DESC
            LIMIT ?
        """, (limit,))

        skills = []
        for row in cursor.fetchall():
            success_rate = (
                row[8] / row[7] if row[7] > 0 else 1.0
            )
            skills.append({
                "name": row[0],
                "trigger": row[1],
                "strategy": row[2],
                "prompt_snippet": row[3],
                "discovered_at": row[4],
                "score_delta": row[5],
                "fields_improved": json.loads(row[6]) if row[6] else [],
                "times_reused": row[7],
                "success_rate": round(success_rate, 2),
            })

        conn.close()
        return skills

    def mark_skill_reused(self, skill_name, succeeded):
        """Track when a skill is reused and whether it worked."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        if succeeded:
            cursor.execute(
                "UPDATE skills SET times_reused = times_reused + 1, "
                "times_succeeded = times_succeeded + 1 WHERE name = ?",
                (skill_name,)
            )
        else:
            cursor.execute(
                "UPDATE skills SET times_reused = times_reused + 1 WHERE name = ?",
                (skill_name,)
            )

        # Deactivate skills with low success rate after enough attempts
        cursor.execute(
            "UPDATE skills SET active = 0 "
            "WHERE times_reused >= 5 AND "
            "CAST(times_succeeded AS REAL) / times_reused < 0.3",
        )

        conn.commit()
        conn.close()

    # ─── Anti-Patterns ──────────────────────────────────────────

    def add_anti_pattern(self, description, iteration, category=None):
        """Record a failed mutation as an anti-pattern.

        If a similar anti-pattern exists, increments its failure count.
        After 3 failures, severity upgrades to 'strong'.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Check if similar anti-pattern exists
        cursor.execute(
            "SELECT id, failed_iterations, times_failed FROM anti_patterns "
            "WHERE description = ?",
            (description,)
        )
        existing = cursor.fetchone()

        if existing:
            failed_iters = json.loads(existing[1])
            failed_iters.append(iteration)
            times_failed = existing[2] + 1
            severity = "strong" if times_failed >= 3 else "mild"

            cursor.execute(
                "UPDATE anti_patterns SET failed_iterations = ?, "
                "times_failed = ?, severity = ? WHERE id = ?",
                (json.dumps(failed_iters), times_failed, severity, existing[0])
            )
        else:
            cursor.execute(
                "INSERT INTO anti_patterns (description, category, "
                "failed_iterations, times_failed, severity) "
                "VALUES (?, ?, ?, 1, 'mild')",
                (description, category, json.dumps([iteration]))
            )

        conn.commit()
        conn.close()

    def get_anti_patterns(self, limit=5):
        """Get the most relevant anti-patterns (strongest first)."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT description, category, failed_iterations,
                   times_failed, severity
            FROM anti_patterns
            ORDER BY
                CASE severity WHEN 'strong' THEN 0 ELSE 1 END,
                times_failed DESC
            LIMIT ?
        """, (limit,))

        patterns = []
        for row in cursor.fetchall():
            patterns.append({
                "description": row[0],
                "category": row[1],
                "failed_iterations": json.loads(row[2]),
                "times_failed": row[3],
                "severity": row[4],
            })

        conn.close()
        return patterns

    # ─── Long-Term Insights ─────────────────────────────────────

    def update_field_difficulty(self, field_accuracy, iteration):
        """Update long-term insight about which fields are hardest.

        Args:
            field_accuracy: dict of field → accuracy (0.0 to 1.0)
            iteration: current iteration number
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Upsert field difficulty insight
        content = json.dumps(field_accuracy)
        cursor.execute(
            "SELECT id FROM insights WHERE insight_type = 'field_difficulty'"
        )
        existing = cursor.fetchone()

        if existing:
            cursor.execute(
                "UPDATE insights SET content = ?, last_updated_iteration = ? "
                "WHERE id = ?",
                (content, iteration, existing[0])
            )
        else:
            cursor.execute(
                "INSERT INTO insights (insight_type, content, "
                "last_updated_iteration) VALUES (?, ?, ?)",
                ("field_difficulty", content, iteration)
            )

        conn.commit()
        conn.close()

    def update_persistent_failures(self, failure_analysis, iteration):
        """Track transcripts that consistently fail across iterations.

        Args:
            failure_analysis: list of failing transcript dicts
            iteration: current iteration number
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Get or create persistent failures insight
        cursor.execute(
            "SELECT id, content FROM insights "
            "WHERE insight_type = 'persistent_failures'"
        )
        existing = cursor.fetchone()

        if existing:
            tracker = json.loads(existing[1])
        else:
            tracker = {}

        # Update failure counts
        current_failures = {f["transcript_id"] for f in failure_analysis}
        for tid in current_failures:
            if tid not in tracker:
                tracker[tid] = {"count": 0, "first_seen": iteration, "scenarios": []}
            tracker[tid]["count"] += 1
            tracker[tid]["last_seen"] = iteration
            # Add scenario if not already tracked
            for f in failure_analysis:
                if f["transcript_id"] == tid and f["scenario"] not in tracker[tid]["scenarios"]:
                    tracker[tid]["scenarios"].append(f["scenario"])

        content = json.dumps(tracker)

        if existing:
            cursor.execute(
                "UPDATE insights SET content = ?, last_updated_iteration = ? "
                "WHERE id = ?",
                (content, iteration, existing[0])
            )
        else:
            cursor.execute(
                "INSERT INTO insights (insight_type, content, "
                "last_updated_iteration) VALUES (?, ?, ?)",
                ("persistent_failures", content, iteration)
            )

        conn.commit()
        conn.close()

    def update_mutation_categories(self, description, status, iteration):
        """Track which categories of mutations tend to work or fail.

        Auto-categorizes mutations by keywords.
        """
        # Simple keyword-based categorization
        categories = {
            "generic": ["generic", "brand", "alternative"],
            "edge_case": ["edge case", "handle", "when", "if the"],
            "formatting": ["format", "json", "structure", "output"],
            "few_shot": ["example", "few-shot", "sample", "demonstration"],
            "instruction": ["instruction", "rule", "explicit", "specify"],
            "context": ["context", "background", "noise", "artifact"],
            "field_specific": ["medication", "dosage", "quantity", "notes", "in_stock"],
        }

        desc_lower = description.lower()
        matched_category = "other"
        for cat, keywords in categories.items():
            if any(kw in desc_lower for kw in keywords):
                matched_category = cat
                break

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            "SELECT id, content FROM insights "
            "WHERE insight_type = 'mutation_categories'"
        )
        existing = cursor.fetchone()

        if existing:
            tracker = json.loads(existing[1])
        else:
            tracker = {}

        if matched_category not in tracker:
            tracker[matched_category] = {"kept": 0, "reverted": 0}

        if status == "kept":
            tracker[matched_category]["kept"] += 1
        else:
            tracker[matched_category]["reverted"] += 1

        content = json.dumps(tracker)

        if existing:
            cursor.execute(
                "UPDATE insights SET content = ?, last_updated_iteration = ? "
                "WHERE id = ?",
                (content, iteration, existing[0])
            )
        else:
            cursor.execute(
                "INSERT INTO insights (insight_type, content, "
                "last_updated_iteration) VALUES (?, ?, ?)",
                ("mutation_categories", content, iteration)
            )

        conn.commit()
        conn.close()

    def get_insights(self):
        """Get all long-term insights."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            "SELECT insight_type, content, last_updated_iteration FROM insights"
        )

        insights = {}
        for row in cursor.fetchall():
            insights[row[0]] = {
                "data": json.loads(row[1]),
                "last_updated": row[2],
            }

        conn.close()
        return insights

    # ─── Transcript Score History ────────────────────────────────

    def record_transcript_scores(self, per_transcript, iteration):
        """Record each transcript's score for trend tracking.

        Args:
            per_transcript: list of dicts from evaluate_batch results
            iteration: current iteration number
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        for result in per_transcript:
            cursor.execute(
                "INSERT INTO transcript_scores (transcript_id, iteration, score) "
                "VALUES (?, ?, ?)",
                (result["transcript_id"], iteration, result["score"])
            )

        conn.commit()
        conn.close()

    def get_transcript_trends(self, min_iterations=3):
        """Get score trends for each transcript.

        Returns transcripts that have been evaluated at least min_iterations times,
        with their score trajectory (improving, declining, stuck).
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT transcript_id,
                   GROUP_CONCAT(score, ',') as scores,
                   COUNT(*) as count,
                   MIN(score) as min_score,
                   MAX(score) as max_score,
                   AVG(score) as avg_score
            FROM transcript_scores
            GROUP BY transcript_id
            HAVING count >= ?
            ORDER BY avg_score ASC
        """, (min_iterations,))

        trends = []
        for row in cursor.fetchall():
            scores = [float(s) for s in row[1].split(",")]
            # Determine trend
            if len(scores) >= 3:
                recent_avg = sum(scores[-3:]) / 3
                early_avg = sum(scores[:3]) / 3
                if recent_avg > early_avg + 0.05:
                    trend = "improving"
                elif recent_avg < early_avg - 0.05:
                    trend = "declining"
                else:
                    trend = "stuck"
            else:
                trend = "insufficient_data"

            trends.append({
                "transcript_id": row[0],
                "scores": scores,
                "count": row[2],
                "min_score": row[3],
                "max_score": row[4],
                "avg_score": round(row[5], 4),
                "trend": trend,
            })

        conn.close()
        return trends

    # ─── Runner Metadata ────────────────────────────────────────

    def record_runner_metadata(self, run_metadata, iteration):
        """Store runner execution stats for this iteration.

        Args:
            run_metadata: dict from evaluate_batch's run_metadata field
            iteration: current iteration number
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            "INSERT INTO runner_metadata "
            "(iteration, total_duration_ms, avg_duration_ms, total_tokens, "
            "total_retries, parse_errors, error_transcripts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                iteration,
                run_metadata.get("total_duration_ms", 0),
                run_metadata.get("avg_duration_ms", 0),
                run_metadata.get("total_tokens", 0),
                run_metadata.get("total_retries", 0),
                run_metadata.get("parse_errors", 0),
                json.dumps(run_metadata.get("error_transcripts", [])),
            )
        )

        conn.commit()
        conn.close()

    def get_problematic_transcripts(self):
        """Identify transcripts that consistently cause parse errors or retries.

        Combines runner metadata with score trends to find truly difficult cases.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Get transcripts that appear in error lists
        cursor.execute("SELECT error_transcripts FROM runner_metadata")
        error_counts = defaultdict(int)
        for row in cursor.fetchall():
            for tid in json.loads(row[0]):
                error_counts[tid] += 1

        conn.close()

        # Combine with score trends
        trends = self.get_transcript_trends(min_iterations=1)
        trend_map = {t["transcript_id"]: t for t in trends}

        problematic = []
        for tid, err_count in sorted(error_counts.items(), key=lambda x: -x[1]):
            info = {"transcript_id": tid, "error_count": err_count}
            if tid in trend_map:
                info["avg_score"] = trend_map[tid]["avg_score"]
                info["trend"] = trend_map[tid]["trend"]
            problematic.append(info)

        return problematic

    # ─── Context Builder (for Mutator) ──────────────────────────

    def build_mutator_context(self):
        """Build the complete memory context string for the Mutator.

        This is the key method — assembles all memory into a single
        text block that gets injected into the Mutator's prompt.
        """
        parts = []

        # 1. Long-term insights
        insights = self.get_insights()

        if "field_difficulty" in insights:
            field_acc = insights["field_difficulty"]["data"]
            # Sort by accuracy (worst first)
            sorted_fields = sorted(field_acc.items(), key=lambda x: x[1])
            parts.append("## FIELD DIFFICULTY RANKING (worst → best)")
            for field, acc in sorted_fields:
                bar = "█" * int(acc * 10) + "░" * (10 - int(acc * 10))
                parts.append(f"  {field:20s} {bar} {acc:.0%}")

        if "persistent_failures" in insights:
            tracker = insights["persistent_failures"]["data"]
            # Find transcripts that fail consistently (3+ times)
            chronic = {
                tid: info for tid, info in tracker.items()
                if info["count"] >= 3
            }
            if chronic:
                parts.append("\n## CHRONICALLY FAILING TRANSCRIPTS")
                parts.append("  These transcripts have failed 3+ iterations in a row:")
                for tid, info in sorted(chronic.items(), key=lambda x: -x[1]["count"]):
                    scenarios = ", ".join(info["scenarios"][:2])
                    parts.append(
                        f"  {tid}: failed {info['count']}x "
                        f"(scenarios: {scenarios})"
                    )

        if "mutation_categories" in insights:
            cats = insights["mutation_categories"]["data"]
            parts.append("\n## MUTATION CATEGORY SUCCESS RATES")
            for cat, counts in sorted(
                cats.items(),
                key=lambda x: x[1]["kept"] / max(x[1]["kept"] + x[1]["reverted"], 1),
                reverse=True,
            ):
                total = counts["kept"] + counts["reverted"]
                rate = counts["kept"] / total if total > 0 else 0
                parts.append(
                    f"  {cat:20s} {counts['kept']} kept / "
                    f"{counts['reverted']} reverted ({rate:.0%} success)"
                )

        # 1b. Transcript trends
        trends = self.get_transcript_trends(min_iterations=3)
        stuck = [t for t in trends if t["trend"] == "stuck"]
        if stuck:
            parts.append("\n## STUCK TRANSCRIPTS (not improving despite mutations)")
            for t in stuck[:5]:
                parts.append(
                    f"  {t['transcript_id']}: avg {t['avg_score']:.2f}, "
                    f"range [{t['min_score']:.2f} – {t['max_score']:.2f}], "
                    f"evaluated {t['count']}x"
                )

        # 1c. Problematic transcripts (causing errors)
        problematic = self.get_problematic_transcripts()
        if problematic:
            parts.append("\n## PROBLEMATIC TRANSCRIPTS (causing parse errors)")
            for p in problematic[:3]:
                parts.append(
                    f"  {p['transcript_id']}: {p['error_count']} parse errors"
                    + (f", avg score {p['avg_score']:.2f}" if "avg_score" in p else "")
                )

        # 2. Skills
        skills = self.get_skills(limit=5)
        if skills:
            parts.append("\n## AVAILABLE SKILLS (proven strategies)")
            parts.append("  Apply these when the trigger condition matches:")
            for skill in skills:
                parts.append(f"\n  Skill: {skill['name']}")
                parts.append(f"    Trigger: {skill['trigger']}")
                parts.append(f"    Strategy: {skill['strategy']}")
                parts.append(
                    f"    Evidence: +{skill['score_delta']:.2f} in iter "
                    f"{skill['discovered_at']}, "
                    f"reused {skill['times_reused']}x "
                    f"({skill['success_rate']:.0%} success)"
                )
                if skill["prompt_snippet"]:
                    snippet = skill["prompt_snippet"][:150]
                    parts.append(f"    Snippet: \"{snippet}...\"")

        # 3. Anti-patterns
        anti_patterns = self.get_anti_patterns(limit=5)
        if anti_patterns:
            parts.append("\n## ANTI-PATTERNS (DO NOT repeat these)")
            for ap in anti_patterns:
                severity_marker = "🚫" if ap["severity"] == "strong" else "⚠️"
                parts.append(
                    f"  {severity_marker} {ap['description']} "
                    f"(failed {ap['times_failed']}x in iterations "
                    f"{ap['failed_iterations']})"
                )

        return "\n".join(parts) if parts else ""

    # ─── Post-Iteration Update ──────────────────────────────────

    def update_after_iteration(self, iteration, score, best_score,
                                score_delta, status, mutation_description,
                                failure_analysis, field_accuracy,
                                prompt_snippet=None,
                                per_transcript=None, run_metadata=None):
        """Called by the Orchestrator after each iteration.

        Updates all memory types based on what happened.
        """
        # 1. Short-term memory
        self.add_short_term({
            "iteration": iteration,
            "score": score,
            "status": status,
            "mutation_description": mutation_description,
        })

        # 2. Long-term insights
        self.update_field_difficulty(field_accuracy, iteration)
        if failure_analysis:
            self.update_persistent_failures(failure_analysis, iteration)
        self.update_mutation_categories(mutation_description, status, iteration)

        # 3. Transcript score history (from Evaluator)
        if per_transcript:
            self.record_transcript_scores(per_transcript, iteration)

        # 4. Runner execution metadata
        if run_metadata:
            self.record_runner_metadata(run_metadata, iteration)

        # 5. Skills or anti-patterns
        if status == "kept" and score_delta > 0:
            # Find which fields improved
            fields_improved = []
            if failure_analysis:
                failed_fields = set()
                for f in failure_analysis:
                    for ff in f.get("failed_fields", []):
                        failed_fields.add(ff["field"])
                fields_improved = [
                    f for f in EXTRACTION_FIELDS if f not in failed_fields
                ]

            self.learn_skill(
                mutation_description=mutation_description,
                score_delta=score_delta,
                iteration=iteration,
                fields_improved=fields_improved,
                prompt_snippet=prompt_snippet,
            )
        elif status == "reverted":
            self.add_anti_pattern(
                description=mutation_description,
                iteration=iteration,
            )

    # ─── Reset ──────────────────────────────────────────────────

    def reset(self):
        """Clear all memory. Used for fresh runs."""
        self.short_term = []

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM skills")
        cursor.execute("DELETE FROM anti_patterns")
        cursor.execute("DELETE FROM insights")
        cursor.execute("DELETE FROM transcript_scores")
        cursor.execute("DELETE FROM runner_metadata")
        conn.commit()
        conn.close()

    # ─── Stats ──────────────────────────────────────────────────

    def get_stats(self):
        """Get memory system statistics."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM skills WHERE active = 1")
        active_skills = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM skills WHERE active = 0")
        retired_skills = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM anti_patterns")
        anti_pattern_count = cursor.fetchone()[0]

        cursor.execute(
            "SELECT COUNT(*) FROM anti_patterns WHERE severity = 'strong'"
        )
        strong_anti_patterns = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM insights")
        insight_count = cursor.fetchone()[0]

        conn.close()

        return {
            "short_term_size": len(self.short_term),
            "active_skills": active_skills,
            "retired_skills": retired_skills,
            "anti_patterns": anti_pattern_count,
            "strong_anti_patterns": strong_anti_patterns,
            "insights": insight_count,
        }


# ─── Self-Test ──────────────────────────────────────────────────
if __name__ == "__main__":
    import tempfile

    print("=" * 60)
    print("  Memory Store Self-Test")
    print("=" * 60)

    # Use temp database for testing
    tmp_db = os.path.join(tempfile.mkdtemp(), "test_memory.db")
    memory = MemoryStore(db_path=tmp_db)

    # Test 1: Short-term memory
    print("\n--- Test 1: Short-term memory ---")
    for i in range(15):
        memory.add_short_term({"iteration": i, "score": 0.3 + i * 0.02})
    assert len(memory.get_short_term()) == 10, "Should keep only last 10"
    assert memory.get_short_term()[0]["iteration"] == 5, "Oldest should be iter 5"
    print(f"  Window size: {len(memory.get_short_term())}")
    print("  ✅ Sliding window works")

    # Test 2: Learn skills
    print("\n--- Test 2: Skills learning ---")
    sid1 = memory.learn_skill(
        mutation_description="Added generic medication detection rules",
        score_delta=0.08,
        iteration=14,
        fields_improved=["generic_available", "generic_name"],
        prompt_snippet="Look for phrases like 'we have the generic'...",
    )
    assert sid1 is not None
    print(f"  Skill created: id={sid1}")

    sid2 = memory.learn_skill(
        mutation_description="Added uncertainty handling for vague answers",
        score_delta=0.05,
        iteration=27,
        fields_improved=["in_stock"],
    )
    assert sid2 is not None
    print(f"  Skill created: id={sid2}")

    # Should not create skill for tiny improvement
    sid3 = memory.learn_skill(
        mutation_description="Minor tweak",
        score_delta=0.01,
        iteration=30,
        fields_improved=[],
    )
    assert sid3 is None
    print("  ✅ Rejected insignificant skill (delta < 0.02)")

    skills = memory.get_skills()
    assert len(skills) == 2
    assert skills[0]["score_delta"] == 0.08  # Sorted by delta
    print(f"  Active skills: {len(skills)}")
    print("  ✅ Skills learning works")

    # Test 3: Anti-patterns
    print("\n--- Test 3: Anti-patterns ---")
    memory.add_anti_pattern("Tried few-shot examples", iteration=5)
    memory.add_anti_pattern("Tried few-shot examples", iteration=12)
    memory.add_anti_pattern("Tried few-shot examples", iteration=23)  # 3rd time → strong

    patterns = memory.get_anti_patterns()
    assert len(patterns) == 1
    assert patterns[0]["times_failed"] == 3
    assert patterns[0]["severity"] == "strong"
    print(f"  Anti-patterns: {len(patterns)}")
    print(f"  Severity: {patterns[0]['severity']} (after 3 failures)")
    print("  ✅ Anti-pattern tracking works")

    # Test 4: Long-term insights
    print("\n--- Test 4: Long-term insights ---")
    memory.update_field_difficulty(
        {"medication": 0.95, "dosage": 0.90, "in_stock": 0.80,
         "generic_available": 0.45, "generic_name": 0.40,
         "quantity": 0.70, "notes": 0.85},
        iteration=20,
    )
    memory.update_persistent_failures(
        [
            {"transcript_id": "t7", "scenario": "Controlled substance", "score": 0.4, "failed_fields": []},
            {"transcript_id": "t13", "scenario": "Cautious pharmacist", "score": 0.5, "failed_fields": []},
        ],
        iteration=20,
    )
    # Add same failures multiple times to make them "persistent"
    for i in range(21, 24):
        memory.update_persistent_failures(
            [{"transcript_id": "t7", "scenario": "Controlled substance", "score": 0.4, "failed_fields": []}],
            iteration=i,
        )

    memory.update_mutation_categories("Added generic detection", "kept", 14)
    memory.update_mutation_categories("Tried few-shot examples", "reverted", 5)
    memory.update_mutation_categories("Added edge case handling", "kept", 20)

    insights = memory.get_insights()
    assert "field_difficulty" in insights
    assert "persistent_failures" in insights
    assert "mutation_categories" in insights
    print(f"  Insights stored: {len(insights)}")
    print("  ✅ Long-term insights work")

    # Test 5: Context builder
    print("\n--- Test 5: Mutator context builder ---")
    context = memory.build_mutator_context()
    assert "FIELD DIFFICULTY" in context
    assert "CHRONICALLY FAILING" in context
    assert "AVAILABLE SKILLS" in context
    assert "ANTI-PATTERNS" in context
    assert "MUTATION CATEGORY" in context
    print(f"  Context length: {len(context)} chars")
    print(f"  Preview:\n")
    for line in context.split("\n")[:20]:
        print(f"    {line}")
    print("    ...")
    print("  ✅ Context builder works")

    # Test 6: Post-iteration update (integrated test)
    print("\n--- Test 6: Post-iteration update ---")
    memory.update_after_iteration(
        iteration=35,
        score=0.82,
        best_score=0.82,
        score_delta=0.04,
        status="kept",
        mutation_description="Added drug abbreviation expansion mappings",
        failure_analysis=[
            {"transcript_id": "t7", "scenario": "Controlled", "score": 0.5,
             "failed_fields": [{"field": "in_stock", "expected": None, "got": False, "detail": "wrong"}]},
        ],
        field_accuracy={"medication": 0.95, "dosage": 0.92, "in_stock": 0.85,
                        "generic_available": 0.70, "generic_name": 0.65,
                        "quantity": 0.75, "notes": 0.88},
    )
    stats = memory.get_stats()
    print(f"  Stats: {json.dumps(stats, indent=4)}")
    assert stats["active_skills"] == 3  # 2 from earlier + 1 new
    print("  ✅ Post-iteration update works")

    # Test 7: Reset
    print("\n--- Test 7: Reset ---")
    memory.reset()
    stats_after = memory.get_stats()
    assert stats_after["active_skills"] == 0
    assert stats_after["anti_patterns"] == 0
    assert stats_after["short_term_size"] == 0
    print(f"  Stats after reset: {json.dumps(stats_after, indent=4)}")
    print("  ✅ Reset works")

    # Cleanup
    os.remove(tmp_db)

    print("\n" + "=" * 60)
    print("  All tests passed! ✅")
    print("=" * 60)