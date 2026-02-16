"""
base_parser.py
-----------------------------------------
Abstract base class for all file-type parsers inside
the vSME File Crawler system.

Each parser must:
    - ingest a file (PDF, text, video, audio, image, ...)
    - generate Level 1 chunks
    - optionally generate deeper Level 2..N chunks
    - return list[UniversalFileChunk]

Hierarchy:
Level 0  = UniversalFileRecord (created by crawler)
Level 1  = Output of parsers (sections, scenes, speaker blocks)
Level 2+ = Derived sub-chunks from chunkers
"""

from __future__ import annotations

import abc
import uuid
import os
from typing import List, Optional

from vsme_file_crawler.models.chunk import UniversalFileChunk
from vsme_file_crawler.models.metadata import RangeMetadata


class BaseParser(abc.ABC):
    """
    Abstract interface for file parsers.

    Every parser returns a list of UniversalFileChunk objects
    representing Level 1 chunks.

    Example:
        pdf_parser = PDFParser()
        level1_chunks = pdf_parser.parse("/files/doc.pdf", root_id="root-xyz")
    """

    supported_extensions: List[str] = []

    # ----------------------------------------------------------------------
    # Required: each parser must implement this
    # ----------------------------------------------------------------------
    @abc.abstractmethod
    def parse(self, file_path: str, root_id: str) -> List[UniversalFileChunk]:
        """
        Parse the input file and extract Level 1 chunks.

        Parameters:
            file_path (str): absolute path to the file.
            root_id (str): ID of the Level 0 root record.

        Returns:
            List[UniversalFileChunk] – Level 1 chunks.
        """
        raise NotImplementedError

    # ----------------------------------------------------------------------
    # Helper methods shared by all parsers
    # ----------------------------------------------------------------------
    def generate_chunk_id(self, prefix: Optional[str] = None) -> str:
        """
        Generate a unique chunk ID.

        Examples:
            c-93ab77
            pdf-38ff21
        """
        random_id = uuid.uuid4().hex[:8]
        if prefix:
            return f"{prefix}-{random_id}"
        return f"c-{random_id}"

    def build_path(self, parent_path: str, index: int) -> str:
        """
        Build hierarchical path like:
        "0/2"          for Level 1
        "0/2/1"        for Level 2
        "0/2/1/5"      for Level 3
        """
        if parent_path.endswith("/"):
            parent_path = parent_path[:-1]
        return f"{parent_path}/{index}"

    def make_chunk(
        self,
        *,
        chunk_id: str,
        root_id: str,
        parent_chunk_id: Optional[str],
        level: int,
        index: int,
        chunk_type: str,
        path: str,
        text_content: Optional[str] = None,
        summary: Optional[str] = None,
        range_metadata: Optional[RangeMetadata] = None,
    ) -> UniversalFileChunk:
        """
        Standard utility method to construct a UniversalFileChunk.
        """
        return UniversalFileChunk(
            chunk_id=chunk_id,
            root_id=root_id,
            parent_chunk_id=parent_chunk_id,
            level=level,
            chunk_index=index,
            chunk_type=chunk_type,
            path=path,
            text_content=text_content,
            summary=summary,
            range=range_metadata,
        )

    # ----------------------------------------------------------------------

    @staticmethod
    def get_extension(path: str) -> str:
        """Return lowercase extension without dot."""
        return os.path.splitext(path)[1].lower().replace(".", "")

    def can_parse(self, file_path: str) -> bool:
        """
        Check if parser supports this file type.
        """
        ext = self.get_extension(file_path)
        return ext in self.supported_extensions

