import os
from dotenv import load_dotenv

load_dotenv()

TOKEN = os.getenv("BOT_TOKEN")

# Google AI Studio Gemini API keys:
# - GOOGLE_API_KEY powers decisions, affection, vision, and acts as fallback for responses.
# - GEMINI_RESPONSE_API_KEY (optional) gives responses a dedicated key.
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_RESPONSE_API_KEY = (os.getenv("GEMINI_RESPONSE_API_KEY") or "").strip() or None
GEMINI_RESPONSE_MODEL = (
    os.getenv("GEMINI_RESPONSE_MODEL")
    or os.getenv("GOOGLE_RESPONSE_MODEL")
    or "gemini-3.5-flash-lite"
).strip()
# Optional ThinkingLevel (e.g. minimal, low, medium, high, xhigh). Empty uses the model's default.
GEMINI_THINKING_LEVEL = (os.getenv("GEMINI_THINKING_LEVEL") or "").strip().upper()
RESPONSE_TIMEOUT = float(os.getenv("RESPONSE_TIMEOUT", "120"))
# Gemini decision model: powers autonomy (join/reply checks), turn interruption,
# and affection scoring via the Decisions API.
GEMINI_DECISION_MODEL = (os.getenv("GEMINI_DECISION_MODEL") or "gemini-decision-1").strip()
# Decide once a channel has been quiet this long; a nonstop channel is still
# checked at least every AUTONOMY_MAX_WAIT_SECONDS.
AUTONOMY_QUIET_SECONDS = float(os.getenv("AUTONOMY_QUIET_SECONDS", "15"))
AUTONOMY_MAX_WAIT_SECONDS = float(os.getenv("AUTONOMY_MAX_WAIT_SECONDS", "120"))
AUTONOMY_MIN_CONFIDENCE = float(os.getenv("AUTONOMY_MIN_CONFIDENCE", "0.5"))
# The reply check: is someone talking directly to nabemono, and does their
# message warrant a reply?
AUTONOMY_REPLY_MIN_CONFIDENCE = float(os.getenv("AUTONOMY_REPLY_MIN_CONFIDENCE", "0.7"))
# It runs right away on each of this many messages after nabemono sends a
# message, and not otherwise. 0 turns the reply check off.
AUTONOMY_REPLY_FOLLOWUP_MESSAGES = int(os.getenv("AUTONOMY_REPLY_FOLLOWUP_MESSAGES", "10"))
# Verbose logging for autonomy and reaction decisions (same as -v / --verbose).
# AUTONOMY_LOG is kept as a backward-compatible alias.
VERBOSE = (
    os.getenv("VERBOSE") or os.getenv("AUTONOMY_LOG") or ""
).strip().lower() in {"1", "true", "yes", "on"}
AUTONOMY_LOG = VERBOSE

# Autonomous emoji reactions: triggered in any channel once a message reaches
# REACTION_MIN_COUNT total reactions. Set to 0 to disable.
REACTION_MIN_COUNT = int(os.getenv("REACTION_MIN_COUNT", "5"))
REACTION_MIN_CONFIDENCE = float(os.getenv("REACTION_MIN_CONFIDENCE", "0.45"))
REACTION_MAX_MESSAGE_AGE_SECONDS = float(
    os.getenv("REACTION_MAX_MESSAGE_AGE_SECONDS", "86400")
)

# Messages per channel kept in short-term memory and sent to the response model
# (the autonomy decision model reads the same messages). Memory grows up to
# RESPONSE_HISTORY_HIGH_WATERMARK and evicts down to RESPONSE_HISTORY_MESSAGES
# (the low watermark) in one batch so the conversation prefix stays cacheable.
RESPONSE_HISTORY_MESSAGES = int(os.getenv("RESPONSE_HISTORY_MESSAGES", "40"))
RESPONSE_HISTORY_HIGH_WATERMARK = int(
    os.getenv("RESPONSE_HISTORY_HIGH_WATERMARK", "65")
)
# Trigger early compaction if stored channel text + tool results exceed this
# character budget (~20k tokens), preventing stale tool dumps from bloating a cycle.
RESPONSE_HISTORY_MAX_CHARS = int(os.getenv("RESPONSE_HISTORY_MAX_CHARS", "80000"))
# Tool results from earlier replies longer than this are replaced with a short
# note when a channel compacts at watermark eviction. The most recent reply's
# results are always kept in full.
OLD_TOOL_RESULT_MAX_CHARS = int(os.getenv("OLD_TOOL_RESULT_MAX_CHARS", "500"))

# Tool rounds allowed in one reply, and what nabemono says when it runs out.
# The turn is saved, so a follow-up like "continue" sees every tool result so far.
RESPONSE_MAX_TOOL_ROUNDS = int(os.getenv("RESPONSE_MAX_TOOL_ROUNDS", "8"))

# Per-channel turn queueing and in-flight interruption settings.
# When a message amends an uncommitted in-flight reply, nabemono cancels the
# draft, waits this long for any extra follow-up lines to land, and restarts.
TURN_INTERRUPT_SETTLE_SECONDS = float(os.getenv("TURN_INTERRUPT_SETTLE_SECONDS", "3"))
TURN_INTERRUPT_MAX_SETTLE_SECONDS = float(os.getenv("TURN_INTERRUPT_MAX_SETTLE_SECONDS", "12"))
TURN_MAX_INTERRUPTIONS = int(os.getenv("TURN_MAX_INTERRUPTIONS", "3"))
TURN_INTERRUPT_SAME_AUTHOR_MENTION_CONFIDENCE = float(
    os.getenv("TURN_INTERRUPT_SAME_AUTHOR_MENTION_CONFIDENCE", "0.55")
)
TURN_INTERRUPT_SAME_AUTHOR_CONFIDENCE = float(
    os.getenv("TURN_INTERRUPT_SAME_AUTHOR_CONFIDENCE", "0.7")
)
TURN_INTERRUPT_OTHER_AUTHOR_CONFIDENCE = float(
    os.getenv("TURN_INTERRUPT_OTHER_AUTHOR_CONFIDENCE", "0.85")
)
RESPONSE_TOOL_LIMIT_MESSAGE = (
    os.getenv("RESPONSE_TOOL_LIMIT_MESSAGE")
    or "i hit my limit on tool calls for this one. say continue and i'll pick up where i left off."
)
RESPONSE_FALLBACK_MESSAGE = (
    os.getenv("RESPONSE_FALLBACK_MESSAGE")
    or "ugh my brain just glitched.. try again in a bit?"
)
# Gemini model for image descriptions (used in describe mode).
GEMINI_VISION_MODEL = (os.getenv("GEMINI_VISION_MODEL") or "gemini-3.5-flash-lite").strip()
# How the response model gets images: "native" attaches the image itself directly
# to Gemini; "describe" sends Gemini's text description in each image's place.
# Native mode also drops the inspect_image tool.
RESPONSE_IMAGE_MODE = (os.getenv("RESPONSE_IMAGE_MODE") or "native").strip().lower()
# Native mode trims attached images down to this many on watermark compaction
# (and triggers early compaction if total attached image bytes exceed the cap).
NATIVE_IMAGE_LIMIT = int(os.getenv("NATIVE_IMAGE_LIMIT", "4"))
NATIVE_IMAGE_MAX_BYTES = int(os.getenv("NATIVE_IMAGE_MAX_BYTES", str(5 * 1024 * 1024)))
NATIVE_IMAGE_TOTAL_MAX_BYTES = int(
    os.getenv("NATIVE_IMAGE_TOTAL_MAX_BYTES", str(18 * 1024 * 1024))
)
VISION_DESCRIPTION_TIMEOUT = float(os.getenv("VISION_DESCRIPTION_TIMEOUT", "20"))

AFFECTION_PATH = os.getenv("AFFECTION_PATH", "affection.csv")

BRAVE_API_KEY = os.getenv("BRAVE_API_KEY")
BRAVE_MAX_RESULTS = int(os.getenv("BRAVE_MAX_RESULTS", "5"))
BRAVE_TIMEOUT = float(os.getenv("BRAVE_TIMEOUT", "20"))
VISIT_PAGE_TIMEOUT = float(os.getenv("VISIT_PAGE_TIMEOUT", "20"))
VISIT_PAGE_MAX_CHARS = int(os.getenv("VISIT_PAGE_MAX_CHARS", "8000"))
VISIT_PAGE_MAX_BYTES = int(os.getenv("VISIT_PAGE_MAX_BYTES", "1000000"))
CHANNEL_HISTORY_DEFAULT_LIMIT = int(
    os.getenv("CHANNEL_HISTORY_DEFAULT_LIMIT", "50")
)
CHANNEL_HISTORY_MAX_RESULTS = int(os.getenv("CHANNEL_HISTORY_MAX_RESULTS", "200"))
CHANNEL_HISTORY_MAX_SCAN = int(os.getenv("CHANNEL_HISTORY_MAX_SCAN", "1000"))
CHANNEL_HISTORY_MAX_CHARS = int(os.getenv("CHANNEL_HISTORY_MAX_CHARS", "12000"))
DISCORD_SEARCH_DEFAULT_LIMIT = int(os.getenv("DISCORD_SEARCH_DEFAULT_LIMIT", "20"))
DISCORD_SEARCH_MAX_RESULTS = int(os.getenv("DISCORD_SEARCH_MAX_RESULTS", "50"))
DISCORD_SEARCH_MAX_CHARS = int(os.getenv("DISCORD_SEARCH_MAX_CHARS", "12000"))
SEND_FILE_MAX_CHARS = int(os.getenv("SEND_FILE_MAX_CHARS", "100000"))
ATTACHMENT_MAX_BYTES = int(os.getenv("ATTACHMENT_MAX_BYTES", str(5 * 1024 * 1024)))
ATTACHMENT_MAX_CHARS = int(os.getenv("ATTACHMENT_MAX_CHARS", "12000"))


def parse_channel_ids(value):
    """CHANNEL_ID as a set of ints: one id, or several separated by commas."""
    ids = set()
    for part in (value or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            ids.add(int(part))
        except ValueError:
            print(f"[CONFIG]: ignoring CHANNEL_ID entry {part!r}: not a number")
    ids.discard(0)
    return frozenset(ids)


# nabemono's channels: one id, or several separated by commas.
CHANNEL_IDS = parse_channel_ids(os.getenv("CHANNEL_ID"))
OWNER_ID = int(os.getenv("OWNER_ID", "0"))
RESPONSE_ANALYTICS_PATH = os.getenv("RESPONSE_ANALYTICS_PATH", "response_analytics.jsonl")
AUTONOMY_ANALYTICS_PATH = os.getenv("AUTONOMY_ANALYTICS_PATH", "autonomy_analytics.jsonl")
REMINDERS_DB_PATH = os.getenv("REMINDERS_DB_PATH", "reminders.sqlite3")
REMINDERS_MAX_PER_USER = int(os.getenv("REMINDERS_MAX_PER_USER", "25"))
CANVAS_DB_PATH = os.getenv("CANVAS_DB_PATH", "canvas.sqlite3")
CANVAS_ENCRYPTION_KEY = os.getenv("CANVAS_ENCRYPTION_KEY", "").strip()
CANVAS_SUMMARY_TIME = os.getenv("CANVAS_SUMMARY_TIME", "07:00").strip()
CANVAS_DEFAULT_TIMEZONE = os.getenv(
    "CANVAS_DEFAULT_TIMEZONE", "America/Los_Angeles"
).strip()
CANVAS_DEFAULT_LOOKAHEAD_DAYS = int(
    os.getenv("CANVAS_DEFAULT_LOOKAHEAD_DAYS", "1")
)
CANVAS_MAX_LOOKAHEAD_DAYS = int(os.getenv("CANVAS_MAX_LOOKAHEAD_DAYS", "30"))
CANVAS_CACHE_SECONDS = int(os.getenv("CANVAS_CACHE_SECONDS", "300"))
CANVAS_FETCH_TIMEOUT = float(os.getenv("CANVAS_FETCH_TIMEOUT", "20"))
CANVAS_FETCH_MAX_BYTES = int(os.getenv("CANVAS_FETCH_MAX_BYTES", "2000000"))
PERSONA_DB_PATH = os.getenv("PERSONA_DB_PATH", "data/persona.sqlite3")
MESSAGE_INDEX_DB_PATH = os.getenv("MESSAGE_INDEX_DB_PATH", "data/message_index.sqlite3")
IOU_DB_PATH = os.getenv("IOU_DB_PATH", "data/iou.sqlite3")
IOU_DEFAULT_CURRENCY = (os.getenv("IOU_DEFAULT_CURRENCY") or "USD").strip().upper() or "USD"
IOU_PROPOSAL_TTL_SECONDS = int(os.getenv("IOU_PROPOSAL_TTL_SECONDS", "86400"))
MESSAGE_INDEX_AUTO_BACKFILL = (
    os.getenv("MESSAGE_INDEX_AUTO_BACKFILL") or "true"
).strip().lower() in {"1", "true", "yes", "on"}
MESSAGE_INDEX_BACKFILL_LIMIT = int(os.getenv("MESSAGE_INDEX_BACKFILL_LIMIT", "500"))
MESSAGE_INDEX_BACKFILL_BATCH = int(os.getenv("MESSAGE_INDEX_BACKFILL_BATCH", "100"))
PERSONA_DASHBOARD_PASSWORD = os.getenv(
    "PERSONA_DASHBOARD_PASSWORD",
    "",
).strip()
WEB_HOST = os.getenv("WEB_HOST", "0.0.0.0")
WEB_PORT = int(os.getenv("WEB_PORT", "8080"))
WEB_BASE_URL = os.getenv("WEB_BASE_URL", "").rstrip("/")
