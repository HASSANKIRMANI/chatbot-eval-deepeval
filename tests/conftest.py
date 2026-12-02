import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GOLDEN_SET = json.loads((ROOT / "tests" / "data" / "golden_set.json").read_text(encoding="utf-8"))

# The model that grades the answers. Defaults to DeepEval's OpenAI judge.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4o-mini")


def pytest_collection_modifyitems(config, items):
    """LLM tests need an API key; skip them (not fail) when it is missing, e.g. on forks."""
    if os.getenv("OPENAI_API_KEY"):
        return
    skip = pytest.mark.skip(reason="OPENAI_API_KEY not set - skipping LLM evaluation tests")
    for item in items:
        if "llm" in item.keywords:
            item.add_marker(skip)
