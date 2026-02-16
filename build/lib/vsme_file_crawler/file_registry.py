"""
Prompt + Chunk Engine — Knowledge Globe vSME
Features:
✔ Combine prompts with chunks
✔ DAG-like execution graph (prompt → chunk → subchunk → ...)
✔ Track lineage for auditability
✔ Versioning for prompts and chunks (SHA-256)
✔ Optional file input
✔ Exportable JSON for registry / knowledge globe
"""

import json
import hashlib
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional, Dict, List, Any
from pathlib import Path

# ==============================================================================
# RESULT CLASS (Chunk produced by a Prompt)
# ==============================================================================
@dataclass
class ChunkResult:
    chunk_version: str
    chunk_id: str
    root_id: str
    semantic_path: str
    prompt_version: str
    processed_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    path: List[Dict[str, Any]] = field(default_factory=list)  # lineage (DAG)

    def next(self, subchunk: "ChunkResult") -> "ChunkResult":
        """Chain subchunk while preserving lineage"""
        subchunk.path = self.path + [asdict(self)]
        return subchunk

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["timestamp"] = self.timestamp.isoformat()
        return data

# ==============================================================================
# PROMPT CLASS (versioned, callable like a prompt engine)
# ==============================================================================
@dataclass
class Prompt:
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    version: str = field(init=False)

    def __post_init__(self):
        self.version = self._compute_version()

    def _compute_version(self) -> str:
        sig = hashlib.sha256(
            f"{self.text}|{json.dumps(self.metadata, sort_keys=True)}".encode()
        ).hexdigest()
        return sig[:12]

# ==============================================================================
# CHUNK CLASS (versioned, can be linked to a prompt)
# ==============================================================================
@dataclass
class Chunk:
    chunk_id: str
    root_id: str
    parent_chunk_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    version: str = field(init=False)

    def __post_init__(self):
        self.version = self._compute_version()

    def _compute_version(self) -> str:
        sig = hashlib.sha256(
            f"{self.chunk_id}|{json.dumps(self.metadata, sort_keys=True)}".encode()
        ).hexdigest()
        return sig[:12]

    # -----------------------------
    # Callable interface
    # -----------------------------
    def __call__(
        self,
        content: str,
        prompt: Optional[Prompt] = None,
        previous: Optional[ChunkResult] = None,
        file_path: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None
    ) -> ChunkResult:
        """
        Create a ChunkResult from this chunk using the content and optional prompt
        """

        if not content or not content.strip():
            raise ValueError("Chunk content cannot be empty.")

        processed_content = content.strip()  # You can extend with summarization, embedding etc.

        semantic_path = self.chunk_id if not self.parent_chunk_id else f"{self.parent_chunk_id}/{self.chunk_id}"

        metadata = dict(self.metadata)
        if extra_metadata:
            metadata.update(extra_metadata)
        if file_path:
            metadata["file_path"] = str(Path(file_path).resolve())

        lineage = []
        if previous:
            lineage = previous.path + [asdict(previous)]

        prompt_version = prompt.version if prompt else "none"

        return ChunkResult(
            chunk_version=self.version,
            chunk_id=self.chunk_id,
            root_id=self.root_id,
            semantic_path=semantic_path,
            prompt_version=prompt_version,
            processed_content=processed_content,
            metadata=metadata,
            path=lineage
        )

    # -----------------------------
    # Export
    # -----------------------------
    def export(self, path: str) -> str:
        data = {
            "chunk_id": self.chunk_id,
            "root_id": self.root_id,
            "parent_chunk_id": self.parent_chunk_id,
            "metadata": self.metadata,
            "tags": self.tags,
            "version": self.version,
            "created_at": self.created_at.isoformat(),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return path

# ==============================================================================
# REGISTRY CLASS
# ==============================================================================
class PromptChunkRegistry:
    """Registry of prompts and chunks to maintain knowledge globe"""

    def __init__(self, persist_path: Optional[Path] = None):
        self.prompts: Dict[str, Prompt] = {}
        self.chunks: Dict[str, Chunk] = {}
        self.persist_path = Path(persist_path) if persist_path else None

    # -----------------------------
    # Prompt management
    # -----------------------------
    def register_prompt(self, prompt: Prompt):
        self.prompts[prompt.version] = prompt

    def get_prompt(self, version: str) -> Optional[Prompt]:
        return self.prompts.get(version)

    # -----------------------------
    # Chunk management
    # -----------------------------
    def register_chunk(self, chunk: Chunk):
        self.chunks[chunk.chunk_id] = chunk

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        return self.chunks.get(chunk_id)

    # -----------------------------
    # Lineage / traversal
    # -----------------------------
    def lineage(self, chunk_result: ChunkResult) -> List[Dict[str, Any]]:
        """Return the full DAG lineage from root prompt → chunk → subchunk"""
        return chunk_result.path + [chunk_result.to_dict()]

    # -----------------------------
    # Export
    # -----------------------------
    def export_registry(self, path: Optional[str] = None) -> str:
        path = path or str(self.persist_path or "prompt_chunk_registry.json")
        data = {
            "prompts": [asdict(p) for p in self.prompts.values()],
            "chunks": [asdict(c) for c in self.chunks.values()]
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return path
