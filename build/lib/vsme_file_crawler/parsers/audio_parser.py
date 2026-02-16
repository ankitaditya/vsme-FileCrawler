"""
Audio parser with Whisper transcription aligned to UniversalFileChunk v2 schema.
"""

import uuid
from pathlib import Path
from typing import Generator
import subprocess
import json as jsonlib

from .base_parser import BaseParser
from ..models.chunk import UniversalFileChunk
from ..models.metadata import FileMetadata

# Optional Whisper import
try:
    import whisper
except ImportError:
    whisper = None

def get_audio_sample_rate(file_path: str) -> int:
    """
    Returns audio sample rate using ffmpeg/ffprobe.
    Defaults to 16000 (Whisper's resampled rate) if probing fails.
    """
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate",
            "-of", "json",
            file_path
        ]
        output = subprocess.check_output(cmd).decode()
        info = jsonlib.loads(output)
        sr = int(info["streams"][0]["sample_rate"])
        return sr
    except Exception:
        return 16000

class AudioParser(BaseParser):

    FILE_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg"}

    def __init__(self, model_name: str = "base"):
        self.model_name = model_name

        if whisper is not None:
            self.model = whisper.load_model(model_name)
        else:
            self.model = None

    # -------------------------------------------------------------------------
    def parse(
        self,
        file_path: Path,
        metadata: FileMetadata
    ) -> Generator[UniversalFileChunk, None, None]:

        # Whisper unavailable → fallback
        if self.model is None:
            yield self._fallback_chunk(file_path, metadata)
            return

        # Transcribe full audio
        yield from self._transcribe(file_path, metadata)

    # -------------------------------------------------------------------------
    def _transcribe(
        self,
        file_path: Path,
        metadata: FileMetadata
    ) -> Generator[UniversalFileChunk, None, None]:

        result = self.model.transcribe(str(file_path), verbose=False)
        segments = result.get("segments", [])
        duration = result.get("duration")

        sample_rate = get_audio_sample_rate(str(file_path))


        # ---------------------------------------------------------------------
        # CREATE ROOT CHUNK (FULL AUDIO)
        # ---------------------------------------------------------------------
        root_id = str(uuid.uuid4())

        root_chunk = UniversalFileChunk(
            chunk_id=root_id,
            root_id=root_id,
            parent_chunk_id=None,
            level=getattr(metadata, "level", 0),
            chunk_index=0,
            chunk_type="audio",
            path=f"{root_id}",

            range={
                    "start_time": 0,
                    "end_time": duration,
                    "frame_start": 0,
                    "frame_end": int(duration * sample_rate),
                },

            text_content=result.get("text", "").strip(),
            summary=None,
            entities=[],
            tags=[],
            sensitive=False,

            embedding_id=None,

            chunk_metadata={
                "file_name": getattr(metadata, "file_name", None),
                "file_type": getattr(metadata, "file_type", None),
                "file_size": getattr(metadata, "file_size", None),
                "file_path": str(file_path),
                "duration": duration,
                "segment_count": len(segments),
            },

            children=[],
            schema_version="v2",
        )

        yield root_chunk

        # ---------------------------------------------------------------------
        # CREATE CHILD CHUNKS FOR WHISPER SEGMENTS
        # ---------------------------------------------------------------------
        for idx, seg in enumerate(segments):

            text = seg.get("text", "").strip()
            if not text:
                continue

            start = seg.get("start")
            end = seg.get("end")

            child_id = str(uuid.uuid4())

            segment_chunk = UniversalFileChunk(
                chunk_id=child_id,
                root_id=root_id,
                parent_chunk_id=root_id,
                level=root_chunk.level + 1,
                chunk_index=idx,
                chunk_type="audio_segment",
                path=f"{root_id}/{idx}",

                range={
                    "start_time": start,
                    "end_time": end,
                    "frame_start": int(start * sample_rate),
                    "frame_end": int(end * sample_rate),
                },

                text_content=text,
                summary=None,
                entities=[],
                tags=[],
                sensitive=False,

                embedding_id=None,

                chunk_metadata={
                    "segment_index": seg.get("id"),
                    "file_name": getattr(metadata, "file_name", None),
                    "file_type": getattr(metadata, "file_type", None),
                    "file_size": getattr(metadata, "file_size", None),
                    "segment_start_frame": int(start * sample_rate),
                    "segment_end_frame": int(end * sample_rate),
                    "sample_rate": sample_rate,
                    "file_path": str(file_path),
                    "segment_duration": end - start,
                },

                children=[],
                schema_version="v2",
            )

            root_chunk.children.append(child_id)
            yield segment_chunk

    # -------------------------------------------------------------------------
    # Fallback when Whisper is unavailable
    # -------------------------------------------------------------------------
    def _fallback_chunk(
        self,
        file_path: Path,
        metadata: FileMetadata
    ) -> UniversalFileChunk:

        content = (
            "[AUDIO PARSER WARNING]\n"
            "Whisper is not installed.\n"
            "Install with:\n"
            "   pip install openai-whisper\n"
            "Audio transcription was skipped."
        )

        chunk_id = str(uuid.uuid4())

        return UniversalFileChunk(
            chunk_id=chunk_id,
            root_id=chunk_id,
            parent_chunk_id=None,
            level=getattr(metadata, "level", 0),
            chunk_index=0,
            chunk_type="audio",
            path=f"{chunk_id}",

            range=None,

            text_content=content,
            summary=None,
            entities=[],
            tags=["fallback", "whisper_missing"],
            sensitive=False,

            embedding_id=None,

            chunk_metadata={
                "file_name": getattr(metadata, "file_name", None),
                "file_type": getattr(metadata, "file_type", None),
                "file_size": getattr(metadata, "file_size", None),
                "file_path": str(file_path),
                "warning": "whisper_missing",
            },

            children=[],
            schema_version="v2",
        )
