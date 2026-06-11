"""Utilities for loading the lab assets, transcribing audio, and reading PDFs.

The transcription step expects an OpenAI API key to be available either in the
environment or in a local `.env` file at the repository root.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import List, Optional, Tuple
from urllib.parse import urlparse
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
DEFAULT_AUDIO = ROOT / "data" / "The_Blueprint_For_Trustworthy_AI.m4a"
DEFAULT_PDF = ROOT / "data" / "ai_hleg_ethics_guidelines_for_trustworthy_ai-en_87F84A41-A6E8-F38C-BFF661481B40077B_60419.pdf"
DEFAULT_TRANSCRIPT = ROOT / "transcripts" / f"{DEFAULT_AUDIO.stem}.txt"


def load_dotenv_file(path: Path = ROOT / ".env") -> None:
    """Load simple KEY=VALUE pairs from a local .env file if it exists."""

    if not path.exists():
        return

    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def transcribe_audio_to_text(
    audio_path: Path, transcript_path: Path, model: str = "whisper-1"
) -> str:
    """Transcribe an audio file and save the transcript locally."""

    load_dotenv_file()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your environment or the repo's .env file."
        )

    try:
        from openai import APIStatusError, OpenAI
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "The openai package is not available in this Python environment."
        ) from exc

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    transcript_path.parent.mkdir(parents=True, exist_ok=True)

    client = OpenAI()

    def transcribe_one(path: Path) -> str:
        with path.open("rb") as audio_file:
            transcript = client.audio.transcriptions.create(model=model, file=audio_file)
        return getattr(transcript, "text", str(transcript))

    def transcribe_segmented() -> str:
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg is required to segment large audio files.")

        segment_seconds = 360
        with tempfile.TemporaryDirectory(prefix="rag_chunking_audio_") as tmpdir:
            segment_dir = Path(tmpdir)
            pattern = segment_dir / f"{audio_path.stem}_%03d.m4a"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(audio_path),
                    "-f",
                    "segment",
                    "-segment_time",
                    str(segment_seconds),
                    "-reset_timestamps",
                    "1",
                    "-c",
                    "copy",
                    str(pattern),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            segment_paths = sorted(segment_dir.glob(f"{audio_path.stem}_*.m4a"))
            if not segment_paths:
                raise RuntimeError("Audio segmentation did not produce any chunks.")

            transcript_parts: list[str] = []
            for segment_path in segment_paths:
                transcript_parts.append(transcribe_one(segment_path))
            return "\n\n".join(transcript_parts)

    try:
        text = transcribe_one(audio_path)
    except APIStatusError as exc:
        if getattr(exc, "status_code", None) == 413 or "Maximum content size limit" in str(exc):
            text = transcribe_segmented()
        else:
            raise

    transcript_path.write_text(text, encoding="utf-8")
    return text


def load_pdf_document(source: str, download_dir: Path = ROOT / "downloads") -> Tuple[Path, bytes]:
    """Load a PDF from a local path or URL and return the local path plus bytes."""

    parsed = urlparse(source)
    if parsed.scheme in {"http", "https"}:
        download_dir.mkdir(parents=True, exist_ok=True)
        filename = Path(parsed.path).name or "downloaded.pdf"
        local_path = download_dir / filename
        with urlopen(source) as response:
            data = response.read()
        local_path.write_bytes(data)
        return local_path, data

    local_path = Path(source).expanduser().resolve()
    if not local_path.exists():
        raise FileNotFoundError(f"PDF file not found: {local_path}")
    data = local_path.read_bytes()
    return local_path, data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Load the lab assets and transcribe the audio.")
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO, help="Path to the podcast audio file.")
    parser.add_argument("--pdf", default=str(DEFAULT_PDF), help="Path or URL to the PDF document.")
    parser.add_argument(
        "--transcript-out",
        type=Path,
        default=DEFAULT_TRANSCRIPT,
        help="Where to save the transcript text.",
    )
    parser.add_argument(
        "--model",
        default="whisper-1",
        help="OpenAI transcription model to use.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    audio_path = Path(args.audio)
    transcript = transcribe_audio_to_text(audio_path, Path(args.transcript_out), model=args.model)
    pdf_path, pdf_bytes = load_pdf_document(args.pdf)

    print(f"Transcribed: {audio_path} -> {args.transcript_out}")
    print(f"Transcript characters: {len(transcript)}")
    print(f"Loaded PDF: {pdf_path}")
    print(f"PDF bytes: {len(pdf_bytes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
