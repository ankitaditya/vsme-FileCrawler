"""
Local File Crawler
- Crawls local file system
- Parses text/pdf/audio/video/image files using available parsers
- Creates partitioned folder storage for chunks
- Maintains a registry.json file for all extracted chunks
"""

import os
from pathlib import Path
from datetime import datetime
from typing import Optional, List

from vsme_file_crawler.config import CONFIG
from vsme_file_crawler.logger import get_logger
from vsme_file_crawler.file_registry import PromptChunkRegistry
from vsme_file_crawler.models.chunk import UniversalFileChunk
from vsme_file_crawler.parsers import (
    text_parser,
    pdf_parser,
    audio_parser,
    video_parser,
    image_parser,
)
from vsme_file_crawler.storage import ChunkStorage

logger = get_logger("LocalCrawler")


class LocalCrawler:
    """Local-only crawler that parses files & stores partitioned chunk outputs."""

    def __init__(self, config=CONFIG):
        self.config = config
        self.registry = PromptChunkRegistry(persist_path=config.registry_file)
        self.storage = ChunkStorage(config=self.config)

    # -----------------------------------------------------------
    # MAIN CRAWL FUNCTION
    # -----------------------------------------------------------
    def crawl(self, root_dir: Optional[Path] = None):
        root_dir = Path(root_dir or self.config.root_dir)

        logger.info(f"Starting local crawl at: {root_dir}")

        for dirpath, dirnames, filenames in os.walk(root_dir):

            # Remove excluded directories
            dirnames[:] = [
                d for d in dirnames if d not in self.config.exclude_dirs
            ]

            for filename in filenames:
                file_path = Path(dirpath) / filename

                if not self._is_allowed_file(file_path):
                    continue

                logger.info(f"Processing file: {file_path}")
                self.process_file(file_path)

    # -----------------------------------------------------------
    # CHECK IF FILE IS ALLOWED
    # -----------------------------------------------------------
    def _is_allowed_file(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in self.config.include_extensions

    # -----------------------------------------------------------
    # PROCESS A SINGLE FILE
    # -----------------------------------------------------------
    def process_file(self, file_path: Path):
        parser = self._select_parser(file_path.suffix.lower())

        if not parser:
            logger.warning(f"No parser for {file_path}, skipping.")
            return

        chunks: List[str] = parser.parse(file_path, self.config)
        timestamp = datetime.now()

        for idx, chunk_text in enumerate(chunks):
            chunk_id = f"{file_path.stem}-c{idx+1}"

            # registry record
            record = UniversalFileChunk(
                chunk_id=chunk_id,
                root_id=file_path.stem,
                parent_chunk_id=None,               # top-level chunk
                range=chunk_text.range if hasattr(chunk_text, 'range') else None,
                chunk_index=idx,
                chunk_type="text",                  # or "pdf", "audio", etc.
                text_content=chunk_text if isinstance(chunk_text, str) else chunk_text.text_content,
                path=str(file_path),
                level=1,
                chunk_metadata={
                    "file_name": file_path.name,
                    "file_path": str(file_path),
                    "created_at": timestamp.isoformat(),
                    "chunk_index": idx
                }
            )
            self.registry.register_chunk(record)

            # Save chunk in storage partitioned by timestamp
            partition_path = self._build_partition_path(timestamp)
            self.storage.write_chunk(record, partition_path)

            logger.info(f"Saved chunk {chunk_id} -> {partition_path}")

    # -----------------------------------------------------------
    # SELECT PARSER BASED ON EXTENSION
    # -----------------------------------------------------------
    def _select_parser(self, ext: str):
        if ext in [".txt", ".md", ".log", ".csv", ".docx",".xlsx"]:
            return text_parser.TextParser()
        if ext == ".pdf":
            return pdf_parser.PDFParser()
        if ext in [".mp3", ".wav"]:
            return audio_parser.AudioParser()
        if ext in [".mp4", ".mov"]:
            return video_parser.VideoParser()
        if ext in [".jpg", ".jpeg", ".png"]:
            return image_parser.ImageParser()
        return None

    # -----------------------------------------------------------
    # BUILD PARTITION PATH (year=/month=/level=)
    # -----------------------------------------------------------
    def _build_partition_path(self, timestamp: datetime) -> Path:
        year = f"year={timestamp.year}"
        month = f"month={timestamp.month:02d}"
        level = "level=1"  # static for now, extend later with hierarchy

        partition = Path(self.config.storage_root) / year / month / level
        partition.mkdir(parents=True, exist_ok=True)
        return partition

    # -----------------------------------------------------------
    # EXPORT REGISTRY TO DISK
    # -----------------------------------------------------------
    def export_registry(self, path: Optional[Path] = None):
        path = path or self.config.registry_file
        self.registry.export_registry(path)
        logger.info(f"Registry exported to: {path}")


# -----------------------------------------------------------
# Example:
# if __name__ == "__main__":
#     crawler = LocalCrawler()
#     crawler.crawl()
#     crawler.export_registry()
# -----------------------------------------------------------
