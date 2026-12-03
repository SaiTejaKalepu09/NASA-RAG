import time
from abc import ABC, abstractmethod
from typing import Literal
from google import genai
from google.genai import types
import ollama
from pydantic import BaseModel
from src.config.logger import get_logger
from src.config.settings import settings

logger = get_logger(__name__)

ProviderName = Literal["gemini", "ollama"]


class LLMResponse(BaseModel):
    """Standardized response returned by any LLM provider."""

    provider: str
    model: str
    answer: str
    latency_seconds: float


class BaseLLMClient(ABC):
    """Abstract interface for LLM generation providers."""

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        raise NotImplementedError


class GeminiLLMClient(BaseLLMClient):
    """Google Gemini API client using the official google-genai SDK."""

    def __init__(self, model_name: str | None = None) -> None:
        if not settings.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add it to your .env file before using Gemini."
            )
        self.model_name = model_name or settings.gemini_model
        self.client = genai.Client(api_key=settings.gemini_api_key)

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        t0 = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,  # Low temperature for factual scientific grounding
            ),
        )
        latency = round(time.perf_counter() - t0, 3)
        return LLMResponse(
            provider="gemini",
            model=self.model_name,
            answer=(response.text or "").strip(),
            latency_seconds=latency,
        )


class OllamaLLMClient(BaseLLMClient):
    """Local Ollama LLM client for offline open-source inference."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.ollama_model
        self.client = ollama.Client(host=settings.ollama_base_url)

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        t0 = time.perf_counter()
        response = self.client.chat(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": 0.1},
        )
        latency = round(time.perf_counter() - t0, 3)
        answer = response.get("message", {}).get("content", "").strip()
        return LLMResponse(
            provider="ollama",
            model=self.model_name,
            answer=answer,
            latency_seconds=latency,
        )


def get_llm_client(provider: ProviderName = "gemini", model_name: str | None = None) -> BaseLLMClient:
    if provider == "gemini":
        return GeminiLLMClient(model_name=model_name)
    if provider == "ollama":
        return OllamaLLMClient(model_name=model_name)
    raise ValueError(f"Unsupported LLM provider: {provider}")