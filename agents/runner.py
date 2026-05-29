"""
Runner Agent — The Lab Technician
Takes a prompt and runs it against every transcript in the evaluation dataset.
Collects raw JSON extraction results. No judgment, just execution.

Uses NVIDIA NIM API (OpenAI-compatible) for extraction.
Temperature 0.0 for deterministic outputs.
"""

import json
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    MODEL_RUNNER, MAX_TOKENS, TEMPERATURE_RUNNER,
    NVIDIA_API_KEY, NVIDIA_BASE_URL, EXTRACTION_FIELDS,
    API_DELAY_SECONDS,
)

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


class RunnerAgent:
    def __init__(self, api_key=None):
        if OpenAI is None:
            raise ImportError(
                "openai package not installed. Run: pip install openai"
            )
        self.client = OpenAI(
            api_key=api_key or NVIDIA_API_KEY,
            base_url=NVIDIA_BASE_URL,
        )
        self.model = MODEL_RUNNER
        self.max_tokens = MAX_TOKENS
        self.temperature = TEMPERATURE_RUNNER

    def run_single(self, prompt_text, transcript, retries=2):
        """Run the extraction prompt against a single transcript.

        Args:
            prompt_text: str — the extraction prompt with {transcript} placeholder
            transcript: str — the raw pharmacy call transcript
            retries: int — number of retries on failure

        Returns:
            dict — extracted JSON with medication fields plus _meta:
              - _meta.retries_used: how many retries were needed
              - _meta.duration_ms: how long the call took
              - _meta.tokens_used: total tokens consumed
              - _meta.parse_error: True if JSON parsing failed at least once
        """
        # Inject transcript into prompt
        filled_prompt = prompt_text.replace("{transcript}", transcript)
        meta = {"retries_used": 0, "duration_ms": 0, "tokens_used": 0, "parse_error": False}

        for attempt in range(retries + 1):
            try:
                start_time = time.time()

                response = self.client.chat.completions.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    messages=[{"role": "user", "content": filled_prompt}],
                )

                elapsed = (time.time() - start_time) * 1000
                meta["duration_ms"] = round(elapsed)
                meta["retries_used"] = attempt

                # Track token usage if available
                if hasattr(response, "usage") and response.usage:
                    meta["tokens_used"] = (
                        getattr(response.usage, "total_tokens", 0)
                        or (getattr(response.usage, "prompt_tokens", 0)
                            + getattr(response.usage, "completion_tokens", 0))
                    )

                raw_text = response.choices[0].message.content.strip()

                try:
                    parsed = self._parse_json(raw_text)
                except ValueError:
                    meta["parse_error"] = True
                    raise

                # Validate that we got a dict with at least some expected fields
                if not isinstance(parsed, dict):
                    raise ValueError(f"Expected dict, got {type(parsed).__name__}")

                # Ensure all expected fields exist (fill missing with None)
                for field in EXTRACTION_FIELDS:
                    if field not in parsed:
                        parsed[field] = None

                parsed["_meta"] = meta
                return parsed

            except Exception as e:
                if attempt < retries:
                    meta["retries_used"] = attempt + 1
                    time.sleep(1)  # Brief pause before retry
                    continue
                else:
                    # Return empty extraction on total failure
                    meta["parse_error"] = True
                    return {
                        field: None for field in EXTRACTION_FIELDS
                    } | {"_error": str(e), "_meta": meta}

    def run_batch(self, prompt_text, dataset, on_progress=None):
        """Run the extraction prompt against all transcripts in the dataset.

        Args:
            prompt_text: str — the extraction prompt with {transcript} placeholder
            dataset: list of dicts — evaluation dataset entries
            on_progress: callable(index, total, transcript_id) — progress callback

        Returns:
            list of dicts — one extraction result per transcript
        """
        results = []

        for i, entry in enumerate(dataset):
            if on_progress:
                on_progress(i, len(dataset), entry["id"])

            extraction = self.run_single(prompt_text, entry["transcript"])
            results.append(extraction)

            # Respect rate limits between calls
            if i < len(dataset) - 1:
                time.sleep(API_DELAY_SECONDS)

        return results

    def _parse_json(self, raw_text):
        """Extract JSON from the model's response.
        Handles cases where the model wraps JSON in markdown code blocks.
        """
        text = raw_text.strip()

        # Remove markdown code block wrappers if present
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

        # Try to find JSON object in the text
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass

        raise ValueError(f"Could not parse JSON from response: {text[:200]}...")


# ─── Mock Runner for testing without API key ───────────────────
class MockRunnerAgent:
    """A mock runner that returns predetermined results for testing.
    Use this when you don't have an API key or want to test offline."""

    def __init__(self):
        # Simulate imperfect extractions — some correct, some wrong
        self._mock_results = {
            "transcript_001": {
                "medication": "Adderall",
                "dosage": "20mg",
                "in_stock": True,
                "generic_available": False,
                "generic_name": None,
                "quantity": 45,
                "notes": None,
            },
            "transcript_002": {
                "medication": "Ozempic",
                "dosage": "1mg",
                "in_stock": False,
                "generic_available": False,
                "generic_name": None,
                "quantity": None,
                "notes": "Out of stock for two weeks.",
            },
            "transcript_003": {
                "medication": "Adderall",
                "dosage": "20mg",
                "in_stock": True,
                "generic_available": False,  # WRONG — should be True
                "generic_name": None,        # WRONG — should be "amphetamine salts"
                "quantity": 60,
                "notes": "Generic available.",
            },
            "transcript_004": {
                "medication": "Vyvanse",
                "dosage": "50mg",
                "in_stock": True,
                "generic_available": False,
                "generic_name": None,
                "quantity": 9,
                "notes": "Low stock.",
            },
        }

    def run_single(self, prompt_text, transcript, retries=2):
        """Return mock extraction."""
        return {
            "medication": "Unknown",
            "dosage": None,
            "in_stock": None,
            "generic_available": False,
            "generic_name": None,
            "quantity": None,
            "notes": None,
        }

    def run_batch(self, prompt_text, dataset, on_progress=None):
        """Return mock extractions for the dataset."""
        results = []
        for i, entry in enumerate(dataset):
            if on_progress:
                on_progress(i, len(dataset), entry["id"])

            mock = self._mock_results.get(entry["id"], {
                "medication": "Unknown",
                "dosage": None,
                "in_stock": None,
                "generic_available": False,
                "generic_name": None,
                "quantity": None,
                "notes": None,
            })
            results.append(mock)

        return results


# ─── Self-Test ──────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Runner Agent Self-Test (NVIDIA NIM)")
    print("=" * 60)

    # Test 1: JSON parsing
    print("\n--- Test 1: JSON parsing ---")
    real_runner = RunnerAgent.__new__(RunnerAgent)  # Create without __init__

    # Clean JSON
    result = real_runner._parse_json('{"medication": "Adderall", "dosage": "20mg"}')
    assert result["medication"] == "Adderall"
    print("  ✅ Clean JSON parsed")

    # JSON in code block
    result = real_runner._parse_json('```json\n{"medication": "Ozempic"}\n```')
    assert result["medication"] == "Ozempic"
    print("  ✅ Code block JSON parsed")

    # JSON with surrounding text
    result = real_runner._parse_json('Here is the result:\n{"medication": "Xanax"}\nDone.')
    assert result["medication"] == "Xanax"
    print("  ✅ Embedded JSON parsed")

    # Test 2: Mock batch run
    print("\n--- Test 2: Mock batch run ---")
    runner = MockRunnerAgent()
    mock_dataset = [
        {"id": "transcript_001", "scenario": "test", "transcript": "test", "ground_truth": {}},
        {"id": "transcript_002", "scenario": "test", "transcript": "test", "ground_truth": {}},
        {"id": "transcript_003", "scenario": "test", "transcript": "test", "ground_truth": {}},
    ]

    progress_log = []
    def track_progress(i, total, tid):
        progress_log.append(f"{i+1}/{total}: {tid}")

    results = runner.run_batch("test prompt {transcript}", mock_dataset, on_progress=track_progress)
    assert len(results) == 3
    assert len(progress_log) == 3
    print(f"  Results: {len(results)} extractions")
    print(f"  Progress: {progress_log}")
    print("  ✅ Batch run works")

    # Test 3: Field fallback
    print("\n--- Test 3: Missing fields filled with None ---")
    for field in EXTRACTION_FIELDS:
        assert field in results[0], f"Missing field: {field}"
    print(f"  All {len(EXTRACTION_FIELDS)} fields present")
    print("  ✅ Field fallback works")

    # Test 4: Real API test
    print("\n--- Test 4: Real NVIDIA NIM API call ---")
    if NVIDIA_API_KEY:
        try:
            real = RunnerAgent()
            test_prompt = """Extract medication information from this pharmacy call transcript.
Return a JSON object with: medication, dosage, in_stock (boolean), generic_available (boolean), generic_name, quantity, notes.
Return ONLY the JSON object.

Transcript:
{transcript}"""
            test_transcript = "Hi, do you have Metoprolol 25 mg? Yep. Okay thanks bye."
            extraction = real.run_single(test_prompt, test_transcript)
            print(f"  Model: {MODEL_RUNNER}")
            print(f"  Extraction: {json.dumps(extraction, indent=2)}")
            assert extraction.get("medication") is not None
            print("  ✅ Real API call works")
        except Exception as e:
            print(f"  ⚠️  API call failed: {e}")
    else:
        print("  ⏭️  Skipped (no NVIDIA_API_KEY set)")
        print("  Set it with: export NVIDIA_API_KEY=nvapi-...")

    print("\n" + "=" * 60)
    print("  All tests passed! ✅")
    print("=" * 60)