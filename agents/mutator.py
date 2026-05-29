"""
Mutator Agent — The Scientist
Analyzes failure patterns from the Evaluator and proposes targeted
improvements to the extraction prompt. Each mutation is strategic,
not random — it targets specific weaknesses identified in the data.

Uses NVIDIA NIM API (OpenAI-compatible) with high temperature for creativity.
"""

import json
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    MODEL_MUTATOR, MAX_TOKENS, TEMPERATURE_MUTATOR,
    NVIDIA_API_KEY, NVIDIA_BASE_URL,
)

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


MUTATOR_SYSTEM_PROMPT = """You are an expert prompt engineer specializing in information extraction from messy, real-world text.

Your job: improve a prompt that extracts structured medication data from pharmacy call transcripts.

The transcripts are raw speech-to-text output from phone calls to pharmacies. They contain:
- Background noise artifacts ([static], [unintelligible])
- Informal speech, interruptions, hold music references
- Pharmacists who are vague, cautious, rushed, or transfer calls
- Controlled substance policies, insurance discussions, stock ordering
- Multiple medications or dosages in one call

The extraction prompt must produce a JSON object with these fields:
- medication: the medication name being asked about
- dosage: the dosage (e.g., "20mg")
- in_stock: true, false, or null (if unable to determine)
- generic_available: true or false
- generic_name: the generic name if mentioned, otherwise null
- quantity: number of units available if mentioned, otherwise null
- notes: any other relevant information, otherwise null

RULES FOR MUTATIONS:
1. Make ONE targeted change per mutation. Don't rewrite the entire prompt.
2. Base your change on the failure analysis — fix what's actually broken.
3. Don't repeat mutations that have already been tried and failed.
4. Keep the {transcript} placeholder — the system injects the actual transcript there.
5. The prompt must always end with an instruction to return ONLY valid JSON.
6. Be specific in your instructions — "handle vague answers" is too general,
   "when the pharmacist says 'I think we might have some' or 'let me check',
   set in_stock to null rather than true" is specific and actionable.

RESPOND WITH EXACTLY THIS JSON FORMAT AND NOTHING ELSE:
{
    "new_prompt": "the full updated prompt text including {transcript} placeholder",
    "mutation_description": "one sentence describing what you changed and why",
    "target_weakness": "which specific failure pattern this addresses"
}"""


class MutatorAgent:
    def __init__(self, api_key=None):
        if OpenAI is None:
            raise ImportError(
                "openai package not installed. Run: pip install openai"
            )
        self.client = OpenAI(
            api_key=api_key or NVIDIA_API_KEY,
            base_url=NVIDIA_BASE_URL,
        )
        self.model = MODEL_MUTATOR
        self.max_tokens = MAX_TOKENS
        self.temperature = TEMPERATURE_MUTATOR

    def propose_mutation(self, current_prompt, experiment_history=None,
                        failure_analysis=None, memory_context=None, retries=2):
        """Propose a strategic mutation to the current prompt.

        Args:
            current_prompt: str — the current best-performing prompt
            experiment_history: list of dicts — recent experiment results
                Each: {iteration, mutation_description, score, status}
            failure_analysis: list of dicts — transcripts that scored poorly
                Each: {transcript_id, scenario, score, failed_fields: [{field, expected, got, detail}]}
            memory_context: str — assembled memory context from MemoryStore.build_mutator_context()

        Returns:
            dict with:
              - new_prompt: str — the mutated prompt
              - mutation_description: str — what changed
              - target_weakness: str — which failure pattern this targets
        """
        user_message = self._build_user_message(
            current_prompt, experiment_history, failure_analysis, memory_context
        )

        for attempt in range(retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    messages=[
                        {"role": "system", "content": MUTATOR_SYSTEM_PROMPT},
                        {"role": "user", "content": user_message},
                    ],
                )

                raw_text = response.choices[0].message.content.strip()
                parsed = self._parse_response(raw_text)

                # Validate the mutation
                self._validate_mutation(parsed, current_prompt)

                return parsed

            except Exception as e:
                if attempt < retries:
                    time.sleep(5)  # Longer delay for rate limit recovery
                    continue
                else:
                    raise RuntimeError(
                        f"Mutator failed after {retries + 1} attempts: {e}"
                    )

    def _build_user_message(self, current_prompt, experiment_history,
                            failure_analysis, memory_context=None):
        """Build the user message with all context for the Mutator."""
        parts = []

        parts.append("## CURRENT BEST PROMPT")
        parts.append(f"```\n{current_prompt}\n```")

        # Inject memory context (skills, anti-patterns, insights)
        if memory_context:
            parts.append(f"\n{memory_context}")

        if experiment_history:
            parts.append("\n## RECENT EXPERIMENT HISTORY (last 10)")
            for exp in experiment_history[-10:]:
                status = "✅ KEPT" if exp.get("status") == "kept" else "❌ REVERTED"
                parts.append(
                    f"  Iter {exp.get('iteration', '?')}: "
                    f"Score {exp.get('score', '?')} | {status} | "
                    f"{exp.get('mutation_description', 'no description')}"
                )

        if failure_analysis:
            parts.append("\n## FAILURE ANALYSIS (transcripts scoring < 0.8)")
            for fail in failure_analysis[:5]:  # Show top 5 worst
                parts.append(
                    f"\n  Transcript: {fail['transcript_id']} "
                    f"({fail['scenario']}) — Score: {fail['score']}"
                )
                for ff in fail.get("failed_fields", []):
                    parts.append(
                        f"    ✗ {ff['field']}: expected {ff['expected']}, "
                        f"got {ff['got']} ({ff['detail']})"
                    )
        else:
            parts.append("\n## FAILURE ANALYSIS")
            parts.append("  No previous evaluation data. This is the first iteration.")
            parts.append("  Propose a general improvement to the extraction prompt.")

        parts.append("\n## YOUR TASK")
        parts.append(
            "Analyze the failures above and propose ONE targeted mutation "
            "to the prompt that will fix the most impactful issue. "
            "Respond with the JSON format specified in your system prompt."
        )

        return "\n".join(parts)

    def _parse_response(self, raw_text):
        """Parse the Mutator's JSON response."""
        text = raw_text.strip()

        # Remove markdown code blocks
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        # Try direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try to find JSON object
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass

        raise ValueError(f"Could not parse Mutator response: {text[:300]}...")

    def _validate_mutation(self, parsed, current_prompt):
        """Validate the mutation output has required fields and is usable."""
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected dict, got {type(parsed).__name__}")

        if "new_prompt" not in parsed:
            raise ValueError("Mutation missing 'new_prompt' field")

        if "mutation_description" not in parsed:
            parsed["mutation_description"] = "No description provided"

        if "target_weakness" not in parsed:
            parsed["target_weakness"] = "Unknown"

        new_prompt = parsed["new_prompt"]

        # Must contain the transcript placeholder
        if "{transcript}" not in new_prompt:
            raise ValueError(
                "Mutated prompt is missing {transcript} placeholder"
            )

        # Must be meaningfully different from current
        if new_prompt.strip() == current_prompt.strip():
            raise ValueError("Mutated prompt is identical to current prompt")

        # Must not be empty or too short
        if len(new_prompt.strip()) < 50:
            raise ValueError("Mutated prompt is too short (< 50 chars)")


# ─── Mock Mutator for testing without API key ──────────────────
class MockMutatorAgent:
    """Returns predetermined mutations for testing."""

    def __init__(self):
        self._iteration = 0
        self._mutations = [
            {
                "new_prompt": (
                    "Extract medication information from this pharmacy call transcript.\n\n"
                    "Pay close attention to:\n"
                    "- The exact medication name and dosage\n"
                    "- Whether the medication is currently in stock (true/false/null if uncertain)\n"
                    "- Whether a generic alternative was mentioned\n\n"
                    "Return a JSON object with: medication, dosage, in_stock, "
                    "generic_available, generic_name, quantity, notes.\n\n"
                    "Transcript:\n{transcript}\n\n"
                    "Return ONLY the JSON object, no other text."
                ),
                "mutation_description": "Added structured attention points for key fields",
                "target_weakness": "General extraction accuracy",
            },
            {
                "new_prompt": (
                    "Extract medication information from this pharmacy call transcript.\n\n"
                    "IMPORTANT RULES:\n"
                    "- If the pharmacist offers a generic version (e.g., 'we have the generic' "
                    "or mentions a different drug name for the same medication), set "
                    "generic_available to true and capture the generic_name.\n"
                    "- Common generics: amphetamine salts (Adderall), escitalopram (Lexapro), "
                    "alprazolam (Xanax), methylphenidate (Ritalin/Concerta).\n"
                    "- If the pharmacist says 'I think we might have some' or gives an uncertain "
                    "answer, set in_stock to null.\n\n"
                    "Return a JSON object with: medication, dosage, in_stock, "
                    "generic_available, generic_name, quantity, notes.\n\n"
                    "Transcript:\n{transcript}\n\n"
                    "Return ONLY the JSON object, no other text."
                ),
                "mutation_description": "Added generic medication detection rules and uncertain stock handling",
                "target_weakness": "generic_available and generic_name fields missing",
            },
            {
                "new_prompt": (
                    "Extract medication information from this pharmacy call transcript.\n\n"
                    "EXTRACTION RULES:\n"
                    "1. Medication: The primary medication being asked about.\n"
                    "2. Dosage: Normalize to format like '20mg', '0.5mg', '5mg'.\n"
                    "3. In Stock:\n"
                    "   - true: pharmacist confirms availability\n"
                    "   - false: pharmacist says out of stock, unavailable, can't get it\n"
                    "   - null: uncertain, pharmacist can't check, suggests calling back\n"
                    "4. Generic: If pharmacist offers or mentions generic alternative, "
                    "set generic_available=true and capture generic_name.\n"
                    "5. Quantity: Extract specific number if mentioned (e.g., '45 tablets'). "
                    "If vague ('plenty', 'a lot'), set to null.\n"
                    "6. Notes: Capture shipping dates, transfer requirements, insurance info, "
                    "or alternative locations mentioned.\n\n"
                    "EDGE CASES:\n"
                    "- 'We can order it' = in_stock: false (not currently available)\n"
                    "- 'We have it at our other location' = in_stock: false for THIS pharmacy\n"
                    "- Pharmacist refuses to share info (controlled substance policy) = in_stock: null\n"
                    "- Background noise [static], [unintelligible] = ignore these artifacts\n\n"
                    "Transcript:\n{transcript}\n\n"
                    "Return ONLY a valid JSON object with the fields above, no other text."
                ),
                "mutation_description": "Added comprehensive edge case handling for ordering, other locations, and controlled substances",
                "target_weakness": "Incorrect in_stock for 'can order' and 'other location' scenarios",
            },
        ]

    def propose_mutation(self, current_prompt, experiment_history=None,
                        failure_analysis=None, memory_context=None, retries=2):
        """Return next predetermined mutation."""
        mutation = self._mutations[self._iteration % len(self._mutations)]
        self._iteration += 1
        return mutation


# ─── Self-Test ──────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Mutator Agent Self-Test (NVIDIA NIM)")
    print("=" * 60)

    seed_prompt = (
        "Extract medication info from this transcript.\n"
        "Return JSON with: medication, dosage, in_stock, "
        "generic_available, generic_name, quantity, notes.\n\n"
        "Transcript:\n{transcript}\n\n"
        "Return ONLY the JSON object."
    )

    # Test 1: Mock mutator
    print("\n--- Test 1: Mock mutation ---")
    mock = MockMutatorAgent()
    result = mock.propose_mutation(seed_prompt)
    assert "new_prompt" in result
    assert "mutation_description" in result
    assert "{transcript}" in result["new_prompt"]
    print(f"  Mutation: {result['mutation_description']}")
    print(f"  Target: {result['target_weakness']}")
    print(f"  Prompt length: {len(result['new_prompt'])} chars")
    print("  ✅ Mock mutation works")

    # Test 2: Sequential mock mutations are different
    print("\n--- Test 2: Sequential mutations differ ---")
    result2 = mock.propose_mutation(seed_prompt)
    assert result2["new_prompt"] != result["new_prompt"]
    print(f"  Mutation 2: {result2['mutation_description']}")
    print("  ✅ Mutations are unique")

    # Test 3: Validation catches bad mutations
    print("\n--- Test 3: Validation ---")
    mutator = MutatorAgent.__new__(MutatorAgent)  # Create without __init__

    # Missing placeholder
    try:
        mutator._validate_mutation(
            {"new_prompt": "Extract meds from transcript. Return JSON."},
            seed_prompt,
        )
        assert False, "Should have raised"
    except ValueError as e:
        print(f"  ✅ Caught missing placeholder: {e}")

    # Identical prompt
    try:
        mutator._validate_mutation(
            {"new_prompt": seed_prompt},
            seed_prompt,
        )
        assert False, "Should have raised"
    except ValueError as e:
        print(f"  ✅ Caught identical prompt: {e}")

    # Too short
    try:
        mutator._validate_mutation(
            {"new_prompt": "Hi {transcript}"},
            seed_prompt,
        )
        assert False, "Should have raised"
    except ValueError as e:
        print(f"  ✅ Caught too-short prompt: {e}")

    # Test 4: JSON parsing
    print("\n--- Test 4: Response parsing ---")
    test_json = json.dumps({
        "new_prompt": "Extract {transcript} medication data. Return ONLY JSON.",
        "mutation_description": "test",
        "target_weakness": "test",
    })
    parsed = mutator._parse_response(f"```json\n{test_json}\n```")
    assert parsed["mutation_description"] == "test"
    print("  ✅ JSON in code block parsed")

    parsed2 = mutator._parse_response(f"Here's my suggestion:\n{test_json}\nHope this helps!")
    assert parsed2["mutation_description"] == "test"
    print("  ✅ Embedded JSON parsed")

    # Test 5: User message building
    print("\n--- Test 5: User message construction ---")
    history = [
        {"iteration": 1, "score": 0.45, "status": "kept", "mutation_description": "Added field list"},
        {"iteration": 2, "score": 0.42, "status": "reverted", "mutation_description": "Tried few-shot"},
    ]
    failures = [
        {
            "transcript_id": "t3",
            "scenario": "Generic offered",
            "score": 0.6,
            "failed_fields": [
                {"field": "generic_available", "expected": True, "got": False, "detail": "missed generic"},
            ],
        },
    ]
    msg = mutator._build_user_message(seed_prompt, history, failures)
    assert "CURRENT BEST PROMPT" in msg
    assert "EXPERIMENT HISTORY" in msg
    assert "FAILURE ANALYSIS" in msg
    assert "generic_available" in msg
    print(f"  Message length: {len(msg)} chars")
    print("  ✅ User message built correctly")

    # Test 6: Real API test
    print("\n--- Test 6: Real NVIDIA NIM API call ---")
    if NVIDIA_API_KEY:
        try:
            real = MutatorAgent()
            mutation = real.propose_mutation(
                seed_prompt,
                experiment_history=history,
                failure_analysis=failures,
            )
            print(f"  Model: {MODEL_MUTATOR}")
            print(f"  Mutation: {mutation['mutation_description']}")
            print(f"  Target: {mutation['target_weakness']}")
            print(f"  New prompt length: {len(mutation['new_prompt'])} chars")
            assert "{transcript}" in mutation["new_prompt"]
            print("  ✅ Real API call works")
        except Exception as e:
            print(f"  ⚠️  API call failed: {e}")
    else:
        print("  ⏭️  Skipped (no NVIDIA_API_KEY set)")
        print("  Set it with: export NVIDIA_API_KEY=nvapi-...")

    print("\n" + "=" * 60)
    print("  All tests passed! ✅")
    print("=" * 60)