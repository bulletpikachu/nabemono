import re

from src import gemini
from src.config import GEMINI_AFFECTION_MODEL
from src.prompts import load_affection_classifier

SCORE_MIN, SCORE_MAX = -10, 10
_THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)
_INT_RE = re.compile(r"[-+]?\d+")


def parse_score(text):
    """Pull the score out of a model reply, ignoring any reasoning text."""
    text = _THINK_RE.sub("", text or "")
    matches = _INT_RE.findall(text)
    if not matches:
        return None
    score = int(matches[-1])
    return max(SCORE_MIN, min(SCORE_MAX, score))


async def affection_classifier(message):
    """Return an integer score from -10 to 10, or None if classification failed."""
    try:
        prompt = load_affection_classifier().replace("{message}", message.content)
        reply = await gemini.generate_text(
            GEMINI_AFFECTION_MODEL, prompt, max_output_tokens=256
        )
    except Exception as error:
        print(f"[AFFECTION ERROR]: {type(error).__name__}: {error}")
        return None

    score = parse_score(reply)
    if score is None:
        print(f"[AFFECTION ERROR]: no score in reply {reply!r:.200}")
        return None
    print(f"[AFFECTION]: {score}")
    return score
