"""Text-to-speech engine using Kokoro TTS and sounddevice.

Implements the TTSProvider protocol for converting narration text into
streamed audio playback via the default audio output device.
"""

import logging
import threading
from typing import Any, Optional

from src.config import AppConfig

logger = logging.getLogger(__name__)


class TTSEngine:
    """Text-to-speech engine using Kokoro TTS for audio generation and sounddevice for playback.

    Degrades gracefully: if Kokoro or sounddevice are unavailable or fail at
    runtime, methods log a warning and return silently instead of raising.
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._voice: str = self._config.tts_voice
        self._speaking = False
        self._lock = threading.Lock()
        self._pipeline: Any = None
        self._kokoro_available: bool = True
        self._sd_available: bool = True

    # ------------------------------------------------------------------
    # Public API (TTSProvider protocol)
    # ------------------------------------------------------------------

    def speak(self, text: str) -> None:
        """Convert *text* to audio via Kokoro and stream it to the default output.

        On any failure (import error, model error, playback error) a warning
        is logged and the method returns silently.
        """
        if not text:
            return

        pipeline = self._get_pipeline()
        if pipeline is None:
            return

        sd = self._get_sounddevice()
        if sd is None:
            return

        with self._lock:
            self._speaking = True

        try:
            for _, _, audio in pipeline(text, voice=self._voice):
                if audio is not None:
                    sd.play(audio, samplerate=24000)
                    sd.wait()
        except Exception as exc:
            logger.warning("TTS playback failed: %s", exc, exc_info=True)
        finally:
            with self._lock:
                self._speaking = False

    def set_voice(self, voice_id: str) -> None:
        """Switch the Kokoro voice preset.

        The new voice takes effect on the next call to :meth:`speak`.
        Resets the cached pipeline so it is rebuilt with the new voice.
        """
        self._voice = voice_id
        self._pipeline = None

    def is_speaking(self) -> bool:
        """Return whether audio playback is currently in progress."""
        with self._lock:
            return self._speaking

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_pipeline(self) -> Any:
        """Return the cached KPipeline, creating it on first use.

        Returns ``None`` (and logs a warning) if Kokoro is not installed or
        the pipeline cannot be initialised.
        """
        if not self._kokoro_available:
            return None

        if self._pipeline is not None:
            return self._pipeline

        try:
            from kokoro import KPipeline  # type: ignore[import-untyped]

            # lang_code 'a' = American English; first char of voice id
            lang_code = self._voice[0] if self._voice else "a"
            self._pipeline = KPipeline(lang_code=lang_code)
            return self._pipeline
        except ImportError:
            logger.warning("kokoro is not installed – TTS disabled")
            self._kokoro_available = False
            return None
        except Exception as exc:
            logger.warning("Failed to initialise Kokoro pipeline: %s", exc, exc_info=True)
            self._kokoro_available = False
            return None

    def _get_sounddevice(self) -> Any:
        """Lazily import and return the ``sounddevice`` module.

        Returns ``None`` (and logs a warning) if the package is not installed.
        """
        if not self._sd_available:
            return None

        try:
            import sounddevice as sd  # type: ignore[import-untyped]

            return sd
        except ImportError:
            logger.warning("sounddevice is not installed – TTS audio output disabled")
            self._sd_available = False
            return None
