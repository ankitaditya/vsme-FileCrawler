"""
chunk.py
---------------------------------
Dataclass representation of the UniversalFileChunk schema.

This model is used for:
- Level 0 (root file record)
- All hierarchical chunk levels (1..N)

It aligns EXACTLY with the JSON schema provided by the user.
"""

from __future__ import annotations
from dataclasses import dataclass, field, is_dataclass, asdict
from typing import Optional, List, Dict, Any
from pathlib import Path

from .metadata import RangeMetadata

def json_safe(obj):
    """
    Fully converts dataclasses, datetime, Path, and custom objects
    into JSON-serializable primitives.
    """
    if obj is None:
        return None

    # dataclass → dict
    if is_dataclass(obj):
        return {k: json_safe(v) for k, v in asdict(obj).items()}

    # datetime → ISO
    if hasattr(obj, "isoformat"):
        try:
            return obj.isoformat()
        except Exception:
            pass

    # pathlib.Path → str
    if isinstance(obj, (str, int, float, bool)):
        return obj

    if isinstance(obj, Path):
        return str(obj)

    # list/tuple
    if isinstance(obj, (list, tuple)):
        return [json_safe(x) for x in obj]

    # dict
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}

    # fallback
    return str(obj)

@dataclass
class UniversalFileChunk:
    """
    Python dataclass aligned to the UniversalFileChunk schema (v2).
    Each chunk represents a node in a hierarchical document/video/audio tree.
    """

    # Required core identifiers
    chunk_id: str
    root_id: str
    parent_chunk_id: Optional[str]
    level: int
    chunk_index: int
    chunk_type: str  # text | audio | video | image | table | slide | scene | region | paragraph ...

    # Tree path, e.g. "0/1/3"
    path: str

    # Range information (pages, timecodes, frames, rows)
    range: Optional[RangeMetadata] = None

    # Content and LLM fields
    text_content: Optional[str] = None
    summary: Optional[str] = None

    # List of { text, type, confidence }
    entities: List[Dict[str, Any]] = field(default_factory=list)

    # Custom tags
    tags: List[str] = field(default_factory=list)

    # True if sensitive content detected
    sensitive: bool = False

    # ID of embedding for vector DB
    embedding_id: Optional[str] = None

    # File-type specific metadata (optional)
    chunk_metadata: Optional[Dict[str, Any]] = None

    # Child chunk_ids
    children: List[str] = field(default_factory=list)

    # Schema version (default v2)
    schema_version: str = "v2"

    # ----------------------------------------------------------------------

    def add_child(self, child_id: str) -> None:
        """Adds a child reference to this chunk."""
        if child_id not in self.children:
            self.children.append(child_id)

    # ----------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to a JSON-compliant dict EXACTLY matching the schema.
        """
        return json_safe(self)

    # ----------------------------------------------------------------------

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "UniversalFileChunk":
        """
        Factory method to reconstruct a chunk from JSON.
        """
        range_obj = None
        if data.get("range"):
            range_obj = RangeMetadata(
                start_page=data["range"].get("start_page"),
                end_page=data["range"].get("end_page"),
                start_time=data["range"].get("start_time"),
                end_time=data["range"].get("end_time"),
                frame_start=data["range"].get("frame_start"),
                frame_end=data["range"].get("frame_end"),
                row_start=data["range"].get("row_start"),
                row_end=data["range"].get("row_end"),
            )

        return UniversalFileChunk(
            chunk_id=data["chunk_id"],
            root_id=data["root_id"],
            parent_chunk_id=data.get("parent_chunk_id"),
            level=data["level"],
            chunk_index=data["chunk_index"],
            chunk_type=data["chunk_type"],
            path=data["path"],
            range=range_obj,
            text_content=data.get("text_content"),
            summary=data.get("summary"),
            entities=data.get("entities", []),
            tags=data.get("tags", []),
            sensitive=data.get("sensitive", False),
            embedding_id=data.get("embedding_id"),
            chunk_metadata=data.get("chunk_metadata"),
            children=data.get("children", []),
            schema_version=data.get("schema_version", "v2"),
        )
