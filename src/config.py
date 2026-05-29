import os
from dotenv import load_dotenv

load_dotenv()

TOKEN = os.getenv("BOT_TOKEN")
INTENT_MODEL = os.getenv("INTENT_MODEL")
RESPONSE_MODEL = os.getenv("RESPONSE_MODEL")
AFFECTION_MODEL = os.getenv("AFFECTION_MODEL")
IMAGE_MODEL = os.getenv("IMAGE_MODEL")
REMINDER_MODEL = os.getenv("REMINDER_MODEL")
CHANNEL_ID = int(os.getenv("CHANNEL_ID"))
GROQ_API_KEY = os.getenv("GROQ_API_KEY")