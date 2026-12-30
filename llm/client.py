import os

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())


class LLMClient:
    """Gemini. Raises when there is no key, and the summarizer then writes the summary itself."""

    def __init__(self, model: str | None = None):
        key = os.getenv("GOOGLE_API_KEY")
        if not key:
            raise ValueError("GOOGLE_API_KEY is not set")
        from google import genai

        seconds = int(os.getenv("LLM_TIMEOUT_SECONDS", "20"))
        self._client = genai.Client(api_key=key, http_options={"timeout": seconds * 1000})
        self._model = model or os.getenv("GEMINI_MODEL", "gemini-flash-latest")

    def generate(self, prompt: str) -> str:
        return (self._client.models.generate_content(model=self._model, contents=prompt, config={"temperature": 0.3}).text or "").strip()
