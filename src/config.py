import os
from dotenv import load_dotenv

load_dotenv()

TOKEN = os.getenv("BOT_TOKEN")

RESPONSE_MODEL = os.getenv("RESPONSE_MODEL")
AFFECTION_MODEL = os.getenv("AFFECTION_MODEL")
MEMORY_EXTRACT_MODEL = os.getenv("MEMORY_EXTRACT_MODEL", RESPONSE_MODEL)

MEMORY_DB_PATH = os.getenv("MEMORY_DB_PATH", "memory.sqlite3")
MEMORY_EMBEDDING_MODEL = os.getenv("MEMORY_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
MEMORY_TOP_K = int(os.getenv("MEMORY_TOP_K", "5"))
MEMORY_MIN_SCORE = float(os.getenv("MEMORY_MIN_SCORE", "0.35"))
MEMORY_MIN_IMPORTANCE = int(os.getenv("MEMORY_MIN_IMPORTANCE", "1"))

CHANNEL_ID = int(os.getenv("CHANNEL_ID", "0"))
RESPONSE_ANALYTICS_PATH = os.getenv("RESPONSE_ANALYTICS_PATH", "response_analytics.jsonl")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
