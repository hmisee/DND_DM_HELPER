"""Speech-to-text engine using faster-whisper and sounddevice.

Implements the STTProvider protocol for microphone capture with energy-based
voice activity detection and Whisper transcription.
"""

import logging
import threading
import time
from typing import Any, Optional

from src.config import AppConfig
from src.errors import AudioInputError
from src.models import Transcript

logger = logging.getLogger(__name__)


def _import_numpy() -> Any:
    """Lazily import numpy."""
    try:
        import numpy as np
        return np
    except ImportError as exc:
        raise AudioInputError("numpy is not installed") from exc


class STTEngine:
    """Speech-to-text engine using sounddevice for capture and faster-whisper for transcription."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._listening = False
        self._audio_buffer: list[Any] = []
        self._stream: Any = None
        self._lock = threading.Lock()
        self._start_time: float = 0.0
        self._model: Any = None

    def start_listening(self) -> None:
        """Begin capturing audio from the default microphone.

        Raises AudioInputError if the microphone is unavailable.
        """
        if self._listening:
            return

        try:
            import sounddevice as sd
        except ImportError as exc:
            raise AudioInputError("sounddevice is not installed") from exc

        with self._lock:
            self._audio_buffer = []
            self._start_time = time.monotonic()

        try:
            stream = sd.InputStream(
                samplerate=16000,
                channels=1,
                dtype="float32",
                callback=self._audio_callback,
            )
            stream.start()
        except Exception as exc:
            raise AudioInputError(f"Microphone unavailable: {exc}") from exc

        self._stream = stream
        self._listening = True

    def stop_listening(self) -> Transcript:
        """Stop capturing and transcribe the buffered audio with faster-whisper.

        Returns a Transcript with the transcribed text, duration, and confidence.
        Raises AudioInputError if not currently listening.
        """
        if not self._listening:
            raise AudioInputError("Not currently listening")

        # Stop the audio stream.
        stream = self._stream
        self._listening = False
        self._stream = None

        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                logger.warning("Error closing audio stream", exc_info=True)

        np = _import_numpy()

        with self._lock:
            duration = time.monotonic() - self._start_time
            if not self._audio_buffer:
                return Transcript(text="", duration_seconds=duration, confidence=0.0)
            audio_data = np.concatenate(self._audio_buffer)

        # Run faster-whisper transcription.
        return self._transcribe(audio_data, duration)

    def is_listening(self) -> bool:
        """Return whether the engine is currently capturing audio."""
        return self._listening

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _audio_callback(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        """Sounddevice stream callback — buffer all incoming audio."""
        if not self._listening:
            return

        np = _import_numpy()
        with self._lock:
            self._audio_buffer.append(indata.copy())

    def _transcribe(self, audio_data: Any, duration: float) -> Transcript:
        """Run faster-whisper on the buffered audio and return a Transcript."""
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise AudioInputError("faster-whisper is not installed") from exc

        np = _import_numpy()

        try:
            if self._model is None:
                self._model = WhisperModel(
                    self._config.whisper_model_size,
                    device="cpu",
                    compute_type="int8",
                )

            audio_flat = audio_data.flatten().astype(np.float32)
            segments, info = self._model.transcribe(audio_flat, beam_size=5)

            text_parts: list[str] = []
            for segment in segments:
                text_parts.append(segment.text.strip())

            text = " ".join(text_parts).strip()
            confidence = 0.0
            if hasattr(info, "language_probability"):
                confidence = float(info.language_probability)

            return Transcript(
                text=text,
                duration_seconds=duration,
                confidence=max(0.0, min(1.0, confidence)),
            )
        except AudioInputError:
            raise
        except Exception as exc:
            logger.warning("Transcription failed: %s", exc, exc_info=True)
            return Transcript(text="", duration_seconds=duration, confidence=0.0)
