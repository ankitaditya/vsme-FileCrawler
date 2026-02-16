"""
metadata.py
---------------------------------
Shared metadata models for the vSME File Crawler.

These models are *not* the main chunk schema but support the chunk builder,
parsers, and storage layer by providing normalized metadata structures.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from pathlib import Path
import hashlib
import mimetypes


# ---------------------------------------------------------------------------
# RANGE METADATA (Shared with UniversalFileChunk.range)
# ---------------------------------------------------------------------------

@dataclass
class RangeMetadata:
    """
    Represents the location range of content inside a file.

    This corresponds to the "range" field in the UniversalFileChunk root schema.
    """

    start_page: Optional[int] = None
    end_page: Optional[int] = None

    start_time: Optional[float] = None
    end_time: Optional[float] = None

    frame_start: Optional[int] = None
    frame_end: Optional[int] = None

    row_start: Optional[int] = None
    row_end: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_page": self.start_page,
            "end_page": self.end_page,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "row_start": self.row_start,
            "row_end": self.row_end,
        }


# ---------------------------------------------------------------------------
# FILE METADATA (For Level 0 Root Chunk)
# ---------------------------------------------------------------------------

@dataclass
class FileMetadata:
    """
    Metadata extracted from an input file before chunking.
    This becomes the foundation for Level-0 (root) UniversalFileRecord.
    """

    file_path: Path
    file_size_bytes: int
    mime_type: str
    created_at: Optional[str] = None
    modified_at: Optional[str] = None

    page_count: Optional[int] = None  # PDF, PPT, DOCX
    duration_seconds: Optional[float] = None  # audio/video
    frame_count: Optional[int] = None  # video
    encoding: Optional[str] = None  # text files
    additional_properties: Dict[str, Any] = field(default_factory=dict)

    @property
    def file_name(self) -> str:
        return self.file_path.name

    @property
    def extension(self) -> str:
        return self.file_path.suffix.lower()

    @staticmethod
    def infer_mime(file_path: Path) -> str:
        mime, _ = mimetypes.guess_type(str(file_path))
        return mime or "application/octet-stream"

    @staticmethod
    def compute_checksum(file_path: Path, algo: str = "sha256") -> str:
        """
        Computes SHA-256 (or other algorithm) checksum of a file.
        """
        h = hashlib.new(algo)
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_name": self.file_name,
            "file_size_bytes": self.file_size_bytes,
            "mime_type": self.mime_type,
            "created_at": self.created_at,
            "modified_at": self.modified_at,
            "page_count": self.page_count,
            "duration_seconds": self.duration_seconds,
            "frame_count": self.frame_count,
            "encoding": self.encoding,
            "additional_properties": self.additional_properties,
        }


# ---------------------------------------------------------------------------
# PARSER METADATA (Used internally by parsers)
# ---------------------------------------------------------------------------

@dataclass
class ParserMetadata:
    """
    A lightweight descriptor that every parser returns when initialized.

    Example:
    ParserMetadata(
        parser_name="PDFParser",
        version="1.0",
        supported_types=["application/pdf"],
        can_extract_text=True,
        can_extract_images=True,
        priority=10
    )
    """

    parser_name: str
    version: str
    supported_types: List[str]

    # capabilities
    can_extract_text: bool = False
    can_extract_tables: bool = False
    can_extract_images: bool = False
    can_extract_audio: bool = False
    can_extract_video: bool = False

    priority: int = 0  # higher priority = preferred parser

    additional_capabilities: Dict[str, Any] = field(default_factory=dict)

    def supports(self, mime_type: str) -> bool:
        """Return True if this parser supports the given MIME type."""
        return mime_type in self.supported_types

    def to_dict(self) -> Dict[str, Any]:
        return {
            "parser_name": self.parser_name,
            "version": self.version,
            "supported_types": self.supported_types,
            "can_extract_text": self.can_extract_text,
            "can_extract_tables": self.can_extract_tables,
            "can_extract_images": self.can_extract_images,
            "can_extract_audio": self.can_extract_audio,
            "can_extract_video": self.can_extract_video,
            "priority": self.priority,
            "additional_capabilities": self.additional_capabilities,
        }
