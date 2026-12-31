from pathlib import Path

from src.config import AFFECTION_PATH


AFFECTION_FILE = Path(AFFECTION_PATH)
DEFAULT_AFFECTION = 50.0

_AFFECTION_THRESHOLDS = (
    (90.0, "love"),
    (80.0, "slight_love"),
    (70.0, "like"),
    (60.0, "slight_like"),
    (40.0, "neutral"),
    (30.0, "slight_dislike"),
    (20.0, "dislike"),
    (10.0, "slight_hate"),
)


def ensure_affection_file():
    AFFECTION_FILE.parent.mkdir(parents=True, exist_ok=True)
    AFFECTION_FILE.touch(exist_ok=True)


def _load_scores() -> dict[str, float]:
    ensure_affection_file()
    scores: dict[str, float] = {}
    for line in AFFECTION_FILE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",", 1)]
        if len(parts) < 2:
            continue
        name, value = parts
        try:
            scores[name] = float(value)
        except ValueError:
            scores[name] = DEFAULT_AFFECTION
    return scores


def _save_scores(scores: dict[str, float]) -> None:
    lines = [f"{name},{value}" for name, value in scores.items()]
    AFFECTION_FILE.write_text(
        "\n".join(lines) + ("\n" if lines else ""),
        encoding="utf-8",
    )


def affection_formula(delta, affection):
    print(f"Calculating affection change: delta={delta}, current_affection={affection}")
    adjusted_delta = float(delta) / 2
    print(f"Adjusted affection change: {adjusted_delta}")
    return adjusted_delta


def update_affection(user, delta):
    scores = _load_scores()
    current = scores.get(user, DEFAULT_AFFECTION)
    scores[user] = current + affection_formula(delta, current)
    _save_scores(scores)


def set_affection(user, new_value):
    scores = _load_scores()
    scores[user] = float(new_value)
    _save_scores(scores)


def get_affection(user):
    return _load_scores().get(user, DEFAULT_AFFECTION)


def affection_ranking():
    return sorted(_load_scores().items(), key=lambda entry: entry[1], reverse=True)


def affection_check(affection):
    for threshold, state in _AFFECTION_THRESHOLDS:
        if affection > threshold:
            return state
    return "hate"
