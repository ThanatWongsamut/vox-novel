import asyncio
import os
from typing import List, Optional
import httpx
from dotenv import load_dotenv

from vox_novel.translators.chat import ChatTranslator

load_dotenv()


class OpenRouterTranslator(ChatTranslator):
    """Translation engine using OpenRouter API supporting models like google/gemma-4-31b-it:free."""

    DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        fallback_models: Optional[List[str]] = None,
        base_url: Optional[str] = None,
        timeout: float = 120.0,
    ):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.model_name = model or os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free")
        
        if fallback_models is not None:
            self.fallback_models = fallback_models
        else:
            env_fallbacks = os.getenv("OPENROUTER_FALLBACK_MODELS")
            if env_fallbacks:
                self.fallback_models = [m.strip() for m in env_fallbacks.split(",") if m.strip()]
            else:
                # No hardcoded fallback. Free variants get withdrawn -- the previous
                # default here pointed at one that no longer exists, so a failure
                # retried against a 404. Set OPENROUTER_FALLBACK_MODELS to opt in.
                self.fallback_models = []

        # OPENROUTER_BASE_URL points the client at any OpenAI-compatible server --
        # Ollama, vLLM, llama.cpp -- so a local GPU can serve translation and
        # speaker attribution with no per-chapter cost and no rate limit.
        self.base_url = (
            base_url or os.getenv("OPENROUTER_BASE_URL") or self.DEFAULT_BASE_URL
        ).rstrip("/")
        self.timeout = timeout

    @property
    def name(self) -> str:
        return f"openrouter ({self.model_name})"

    def _get_headers(self) -> dict:
        key = self.api_key or os.getenv("OPENROUTER_API_KEY")
        headers = {
            "HTTP-Referer": "https://github.com/vox-novel",
            "X-Title": "VoxNovel",
            "Content-Type": "application/json",
        }
        if key:
            headers["Authorization"] = f"Bearer {key}"
        elif self.base_url.rstrip("/") == self.DEFAULT_BASE_URL:
            # OpenRouter itself always needs one. A local OpenAI-compatible
            # server such as Ollama does not, and refusing here made speaker
            # detection against one fail on every chunk.
            raise ValueError(
                "OPENROUTER_API_KEY is not set. Please set it in your environment or in a .env file."
            )
        return headers

    async def _call_chat_completion(
        self,
        messages: list,
        temperature: float = 0.3,
        response_format: Optional[dict] = None,
        status_callback: Optional[callable] = None,
        max_retries: int = 4,
        max_tokens: Optional[int] = None,
        require_schema_support: bool = False,
    ) -> str:
        headers = self._get_headers()
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
        }
        if require_schema_support:
            payload["provider"] = {"require_parameters": True}
        # Without this OpenRouter reserves the model's whole context window, which a
        # low-balance account cannot afford even for a one-line answer.
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        # Enable OpenRouter native model fallbacks
        models_chain = [self.model_name]
        for fb in self.fallback_models:
            if fb not in models_chain:
                models_chain.append(fb)
        if len(models_chain) > 1:
            payload["models"] = models_chain

        if response_format:
            payload["response_format"] = response_format

        last_error = ""
        async with httpx.AsyncClient(headers=headers, timeout=self.timeout) as client:
            for attempt in range(max_retries):
                try:
                    resp = await client.post(f"{self.base_url}/chat/completions", json=payload)
                except httpx.RequestError as exc:
                    if attempt < max_retries - 1:
                        await asyncio.sleep(2.0 * (attempt + 1))
                        continue
                    raise RuntimeError(f"OpenRouter connection error: {exc}")

                if resp.status_code == 200:
                    data = resp.json()
                    return data["choices"][0]["message"]["content"]

                last_error = resp.text

                # Handle HTTP 429 Rate Limit (e.g. upstream shared pool exhaustion)
                if resp.status_code == 429:
                    wait_seconds = 8 * (attempt + 1)
                    try:
                        err_json = resp.json()
                        metadata = err_json.get("error", {}).get("metadata", {})
                        if "retry_after_seconds" in metadata:
                            wait_seconds = min(int(metadata["retry_after_seconds"]), 65)
                        elif "Retry-After" in resp.headers:
                            wait_seconds = min(int(resp.headers["Retry-After"]), 65)
                    except Exception:
                        pass

                    if attempt < max_retries - 1:
                        msg = f"Rate limit reached upstream (429). Waiting {wait_seconds}s before retrying (attempt {attempt + 1}/{max_retries})..."
                        if status_callback:
                            if asyncio.iscoroutinefunction(status_callback):
                                await status_callback(msg)
                            else:
                                status_callback(msg)
                        await asyncio.sleep(wait_seconds)
                        continue

                # Handle temporary 5xx gateway/server errors
                if resp.status_code in (502, 503, 504) and attempt < max_retries - 1:
                    await asyncio.sleep(3.0 * (attempt + 1))
                    continue

                raise RuntimeError(
                    f"OpenRouter API error (Status {resp.status_code}): {resp.text}"
                )

        raise RuntimeError(
            f"OpenRouter API failed after {max_retries} attempts: {last_error}"
        )
