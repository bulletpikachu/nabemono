import math

from src import gemini
from src.config import GEMINI_DECISION_MODEL
from src.prompts import clean_content, load_affection_classifier

# Ordered rubric levels for the Decisions API score question (index 0..N-1).
# Each entry maps a rubric level to its affection delta on the [-10, 10] scale.
SCORE_LEVELS = (
    (-10, "Severely abusive, hateful, or viciously insulting toward nabemono."),
    (-5, "Explicitly insulting, hostile, or mean toward nabemono."),
    (-2, "Rude, disrespectful, or impatient toward nabemono."),
    (0, "Neutral, casual, or matter-of-fact."),
    (2, 'Polite, friendly, or appreciative, such as saying "please" or "thank you".'),
    (5, "Explicitly complimentary, warm, or very kind toward nabemono."),
    (10, "Deeply affectionate, heartfelt praise, or an enthusiastic compliment toward nabemono."),
)
SCORE_VALUES = tuple(value for value, _ in SCORE_LEVELS)
SCORE_CRITERIA = [description for _, description in SCORE_LEVELS]
SCORE_MIN, SCORE_MAX = SCORE_VALUES[0], SCORE_VALUES[-1]


def _field(obj, name):
    """A field of an SDK response object or of a plain dict."""
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _clean_text(message):
    if getattr(message, "mentions", None):
        raw = clean_content(message)
    else:
        raw = getattr(message, "content", None) or ""
    return raw.strip()


def build_input(message):
    text = _clean_text(message)
    author = getattr(getattr(message, "author", None), "name", None)
    if author:
        line = f"{author}: {text}" if text else f"{author}:"
    else:
        line = text
    return f"Discord message to nabemono:\n{line}\n"


def build_questions():
    return {
        "affection": {
            "type": "score",
            "instructions": load_affection_classifier(),
            "criteria": list(SCORE_CRITERIA),
        }
    }


def _to_finite_float(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _score_from_probabilities(probabilities):
    if not isinstance(probabilities, dict) or not probabilities:
        return None
    total = 0.0
    weighted = 0.0
    for key, prob in probabilities.items():
        if isinstance(key, bool):
            return None
        try:
            index = int(key)
        except (TypeError, ValueError):
            return None
        if index < 0 or index >= len(SCORE_VALUES):
            return None
        p = _to_finite_float(prob)
        if p is None or p < 0.0:
            return None
        total += p
        weighted += p * SCORE_VALUES[index]
    if total <= 0.0:
        return None
    return weighted / total


def _score_from_expected_level(raw_score):
    level = _to_finite_float(raw_score)
    if level is None:
        return None
    max_index = len(SCORE_VALUES) - 1
    level = max(0.0, min(float(max_index), level))
    low = int(math.floor(level))
    high = min(low + 1, max_index)
    frac = level - low
    return SCORE_VALUES[low] + (SCORE_VALUES[high] - SCORE_VALUES[low]) * frac


def parse_score(result):
    """Map a Decisions API ScoreAnswer to an integer affection delta in [-10, 10], or None."""
    answers = _field(result, "answers") or {}
    affection = _field(answers, "affection")
    if affection is None:
        return None

    probabilities = _field(affection, "probabilities")
    if probabilities is not None and probabilities != {}:
        expected = _score_from_probabilities(probabilities)
    else:
        expected = _score_from_expected_level(_field(affection, "score"))

    if expected is None:
        return None
    score = int(round(expected))
    return max(SCORE_MIN, min(SCORE_MAX, score))


async def affection_classifier(message):
    """Return an integer score from -10 to 10, or None if classification failed."""
    try:
        result = await gemini.decide(
            GEMINI_DECISION_MODEL,
            build_input(message),
            build_questions(),
        )
    except Exception as error:
        print(f"[AFFECTION ERROR]: {type(error).__name__}: {error}")
        return None

    score = parse_score(result)
    if score is None:
        print(f"[AFFECTION ERROR]: unreadable decision result {result!r:.200}")
        return None
    print(f"[AFFECTION]: {score}")
    return score
