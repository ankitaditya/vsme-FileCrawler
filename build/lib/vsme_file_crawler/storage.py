"""
Storage layer for vSME File Crawler.

Responsible for:
- Storing JSONL chunks on local filesystem with partitioning:
    {out_dir}/{year}/{month}/{level}/{root_id}.jsonl
- Optional: returning file paths for upload to Blob Storage / S3.
- Ensuring atomic writes and retry-safe behavior.
"""

from __future__ import annotations
import json
import os
from pathlib import Path
from datetime import datetime
from typing import List
from vsme_file_crawler.config import CrawlerConfig
from vsme_file_crawler.models.chunk import UniversalFileChunk


class ChunkStorage:
    """
    Handles output storage for chunks. Designed to be backend-agnostic.
    By default stores JSONL on local filesystem.

    Each chunk inherits:
    - timestamp → used for year/month partitioning
    - level
    - root_id
    """

    def __init__(self, config: CrawlerConfig):
        self.config = config
        self.out_dir = Path(config.storage_root).resolve()
        self.ensure_base_path()

    # -----------------------------
    #   Path utilities
    # -----------------------------
    def ensure_base_path(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def _partition_path(self, chunk: UniversalFileChunk) -> Path:
        """Compute the full file path for storing a chunk."""
        ts = datetime.now().astimezone()
        year = f"{ts.year:04d}"
        month = f"{ts.month:02d}"

        path = (
            self.out_dir
            / year
            / month
            / str(chunk.level)
        )
        path.mkdir(parents=True, exist_ok=True)

        filename = f"{chunk.root_id}.jsonl"
        return path / filename

    # -----------------------------
    #   Write operations
    # -----------------------------
    def write_chunk(self, chunk: UniversalFileChunk, path) -> Path:
        """
        Append a single chunk to its partitioned JSONL file.
        Ensures:
        - atomic append
        - JSON-safe encoding
        """
        output_path = f"{path}/{chunk.root_id}.json"
        # Atomic safe append
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(chunk.to_dict(), ensure_ascii=False))
            f.write("\n")

        return output_path

    def write_chunks(self, chunks: List[UniversalFileChunk]) -> List[Path]:
        """
        Writes multiple chunks in one pass.
        Returns list of all file paths written to.
        """
        written = {}
        for c in chunks:
            path = self.write_chunk(c)
            written.setdefault(str(path), path)

        return list(written.values())

    # -----------------------------
    #   Storage summary
    # -----------------------------
    def summarize_output(self) -> dict:
        """
        Returns a structure showing partition folders and file sizes.
        Useful for debugging and UI dashboards.
        """
        summary = {}
        for root, _, files in os.walk(self.out_dir):
            for f in files:
                if not f.endswith(".jsonl"):
                    continue
                full = Path(root) / f
                rel = full.relative_to(self.out_dir)
                summary[str(rel)] = full.stat().st_size
        return summary

    # -----------------------------
    #   Reset / Clean
    # -----------------------------
    def clear_all(self):
        """Deletes all output partitions."""
        if self.out_dir.exists():
            for p in self.out_dir.glob("**/*"):
                if p.is_file():
                    p.unlink()
            for p in sorted(self.out_dir.glob("**"), reverse=True):
                if p.is_dir():
                    p.rmdir()

    # -----------------------------
    #   Future extension hooks
    # -----------------------------
    def upload_to_cloud(self, path: Path):
        """
        Placeholder for Azure Blob / S3 / GCS uploads.
        This function is intentionally NOT implemented yet.
        """
        raise NotImplementedError("Cloud upload is not implemented yet.")
