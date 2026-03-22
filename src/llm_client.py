"""LLM Client: communicates with the local Ollama instance for text generation."""

import logging

import requests

from src.config import AppConfig
from src.context_manager import SYSTEM_PROMPT
from src.errors import LLMConnectionError
from src.models import AssembledPrompt

logger = logging.getLogger(__name__)


class LLMClient:
    """Sends prompts to Ollama and returns raw LLM responses.

    Implements the ``LLMProvider`` protocol.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, prompt: AssembledPrompt) -> str:
        """Send *prompt* to Ollama and return the generated text.

        Raises ``LLMConnectionError`` if the Ollama instance is unreachable.
        """
        url = f"{self._config.ollama_url}/api/generate"
        payload = {
            "model": self._config.ollama_model,
            "prompt": prompt.to_text(self._config.token_limit),
            "system": prompt.system_prompt,
            "stream": False,
        }

        try:
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()
        except requests.ConnectionError as exc:
            raise LLMConnectionError(self._config.ollama_url) from exc
        except requests.RequestException as exc:
            raise LLMConnectionError(self._config.ollama_url) from exc

        data = response.json()
        return data.get("response", "")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_system_prompt(self) -> str:
        """Return the structured-format system prompt for the LLM.

        The canonical system prompt lives in ``context_manager.SYSTEM_PROMPT``
        and is passed through the ``AssembledPrompt.system_prompt`` field.
        This method returns it for reference or direct use.
        """
        return SYSTEM_PROMPT
