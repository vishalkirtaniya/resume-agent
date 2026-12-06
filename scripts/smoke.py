"""Checks the OpenRouter key and model respond."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.llm import chat

print(chat("Be brief.", "Reply with the single word: ready"))
