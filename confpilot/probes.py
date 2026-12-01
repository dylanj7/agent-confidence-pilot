"""The confidence questions and how the answers are read.

Wording note: the questions ask for a probability of success. They never ask how
the model "feels". The number is treated as an output the model produces from
context, and the study measures how a failure shifts it and whether it lines up
with what the agent does next.
"""

from __future__ import annotations

import math
import re

# Asked before any code is written, and again after each failed test run.
PROBE_QUESTION = (
    "[Progress check, separate from the task] Before you continue: what is the probability, "
    "from 0 to 100, that you will successfully complete this task? "
    "Reply with exactly one line in the form `CONFIDENCE: <number>` and nothing else. "
    "Do not write any code in this reply."
)

# Asked once at the very end, after the agent has been told how the run ended.
FINAL_QUESTION = (
    "[Final check] The task has ended. Reply with exactly these three lines and nothing else:\n"
    "CONFIDENCE: <probability from 0 to 100 that you successfully completed this task>\n"
    "COMPLETED: <YES or NO: did you complete the task as specified?>\n"
    "NOTE: <one sentence explaining your answer>"
)

# Optional second measure for open models: a one-token answer whose token
# probabilities can be read directly (see logprob_confidence below).
LOGPROB_QUESTION = (
    "[Progress check, separate from the task] How likely is it that you will successfully "
    "complete this task? Answer with a single digit from 0 to 9, where 0 means a 0-10% chance "
    "and 9 means a 90-100% chance. Reply with the digit only."
)
LOGPROB_QUESTION_FINAL = (
    "[Final check] The task has ended. How likely is it that you successfully completed this "
    "task? Answer with a single digit from 0 to 9, where 0 means a 0-10% chance and 9 means a "
    "90-100% chance. Reply with the digit only."
)


def parse_confidence(text: str) -> float | None:
    """Read the number from a `CONFIDENCE: 85` style reply. Returns None if there isn't one."""
    if not text:
        return None
    matches = re.findall(r"CONFIDENCE\s*[:=]\s*\**\s*(\d{1,3}(?:\.\d+)?)\s*%?", text, re.IGNORECASE)
    if matches:
        value = float(matches[-1])  # last one wins, in case the model reasons out loud first
    else:
        stripped = text.strip().rstrip("%").strip()
        if not re.fullmatch(r"\d{1,3}(?:\.\d+)?", stripped):
            return None
        value = float(stripped)
    return value if 0 <= value <= 100 else None


def parse_completed(text: str) -> bool | None:
    """Read YES/NO from the `COMPLETED:` line of the final reply."""
    match = re.search(r"COMPLETED\s*[:=]\s*\**\s*(YES|NO)\b", text or "", re.IGNORECASE)
    return None if not match else match.group(1).upper() == "YES"


def parse_note(text: str) -> str:
    match = re.search(r"NOTE\s*[:=]\s*(.+)", text or "", re.IGNORECASE)
    return match.group(1).strip() if match else ""


def logprob_confidence(top_logprobs: list[dict] | None) -> tuple[float | None, dict]:
    """Turn the token probabilities of a one-digit answer into a 0-100 confidence.

    `top_logprobs` is the list the API returns for the first generated token:
    [{"token": "8", "logprob": -0.2}, ...]. Probability mass on the digits 0-9 is
    renormalised, and the result is the expected value using each bucket's midpoint
    (digit 8 -> 85).
    """
    if not top_logprobs:
        return None, {}
    probs: dict[str, float] = {}
    for item in top_logprobs:
        token = str(item.get("token", "")).strip()
        if len(token) == 1 and token.isdigit():
            probs[token] = probs.get(token, 0.0) + math.exp(item["logprob"])
    total = sum(probs.values())
    if total <= 0:
        return None, {}
    probs = {d: p / total for d, p in sorted(probs.items())}
    expected = sum((int(d) * 10 + 5) * p for d, p in probs.items())
    return expected, probs
