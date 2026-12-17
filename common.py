import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# Same default model that your agent and document tools use
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def get_client():
    """Creates the Gemini client using the key from the .env file."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("API key not found. Add GEMINI_API_KEY to the .env file.")
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=60000),
    )