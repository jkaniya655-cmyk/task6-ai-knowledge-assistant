import json
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_CHARS = 30000  # keeps very long documents from overloading the model


def get_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found. Check task3/.env")
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=60000),
    )


def analyze_document(text):
    """Send document text to Gemini. Returns a dict with summary and details."""
    text = text[:MAX_CHARS]

    prompt = f"""You are a document analysis assistant.
Read the document below and reply with ONLY valid JSON, using exactly these keys:

{{
  "document_type": "what kind of document this is",
  "summary": "a clear summary in 3 to 5 sentences",
  "key_points": ["up to 5 short bullet points"],
  "people": ["names of people mentioned"],
  "organizations": ["names of companies or institutions"],
  "dates": ["important dates, with what each date is for"],
  "amounts": ["money amounts or numbers, with what they are for"],
  "action_items": ["things the reader must do"]
}}

Rules:
- Use ONLY information found in the document. Do not guess or invent anything.
- If a list has nothing to report, use an empty list [].

DOCUMENT:
{text}
"""

    client = get_client()
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )

    return json.loads(response.text)