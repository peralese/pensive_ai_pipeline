from __future__ import annotations

from pathlib import Path

try:
    from openai import OpenAI
except ModuleNotFoundError:  # pragma: no cover - allows CLI help pre-install
    OpenAI = None  # type: ignore[assignment]


class WhisperTranscriptionError(RuntimeError):
    """Raised when transcription fails."""


class WhisperAPIClient:
    def __init__(self, api_key: str, model: str = "whisper-1") -> None:
        if OpenAI is None:
            raise WhisperTranscriptionError(
                "openai package is not installed. Run: pip install -r requirements.txt"
            )
        if not api_key:
            raise WhisperTranscriptionError("OPENAI_API_KEY is not set.")
        self._client = OpenAI(api_key=api_key)
        self._model = model

    def transcribe_file(self, audio_path: Path) -> str:
        if not audio_path.exists():
            raise WhisperTranscriptionError(f"Audio file does not exist: {audio_path}")
        if audio_path.suffix.lower() not in {".mp3", ".wav", ".m4a"}:
            raise WhisperTranscriptionError(
                f"Unsupported audio format '{audio_path.suffix}'. "
                "Allowed formats: .mp3, .wav, .m4a"
            )

        try:
            with audio_path.open("rb") as file_obj:
                response = self._client.audio.transcriptions.create(
                    model=self._model,
                    file=file_obj,
                )
        except Exception as exc:  # pragma: no cover - network/service failures
            raise WhisperTranscriptionError(f"Whisper transcription failed: {exc}") from exc

        text = getattr(response, "text", "")
        if not text:
            raise WhisperTranscriptionError("Whisper API returned an empty transcript.")
        return text
