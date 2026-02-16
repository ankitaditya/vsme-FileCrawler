"""
vSME File Crawler
- Orchestrates file system crawling, parsing, chunking, and registry updates
- Fully configurable via config.py (AWS Glue-like)
- Supports text, PDF, audio, video, image
"""

import os
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field, asdict


from vsme_file_crawler.config import CONFIG
from vsme_file_crawler.logger import get_logger
from vsme_file_crawler.file_registry import Prompt, PromptChunkRegistry
from vsme_file_crawler.models.chunk import UniversalFileChunk
from vsme_file_crawler.parsers import (
    text_parser,
    pdf_parser,
    audio_parser,
    video_parser,
    image_parser,
)
from vsme_file_crawler.storage import StorageHandler

logger = get_logger("vSME_Crawler")


class VSMECrawler:
    def __init__(self, config=CONFIG):
        self.config = config
        self.registry = PromptChunkRegistry(persist_path=config.registry_file)
        self.storage = StorageHandler(root=self.config.storage_root)

    # -----------------------------
    # Main crawl entry point
    # -----------------------------
    def crawl(self, root_dir: Optional[Path] = None):
        root_dir = Path(root_dir or self.config.root_dir)
        logger.info(f"Starting crawl at: {root_dir}")
        for dirpath, dirnames, filenames in os.walk(root_dir):
            # Skip excluded directories
            dirnames[:] = [d for d in dirnames if d not in self.config.exclude_dirs]

            for filename in filenames:
                file_ext = Path(filename).suffix.lower()
                if file_ext not in self.config.include_extensions:
                    continue
                file_path = Path(dirpath) / filename
                logger.info(f"Processing file: {file_path}")
                self.process_file(file_path)

    # -----------------------------
    # Dispatch file to parser
    # -----------------------------
    def process_file(self, file_path: Path):
        file_ext = file_path.suffix.lower()

        # Read / parse file depending on type
        if file_ext in [".txt"] and self.config.text_parser:
            content_chunks = text_parser.TextParser().parse(file_path, self.config)
        elif file_ext in [".pdf"] and self.config.pdf_parser:
            content_chunks = pdf_parser.PDFParser().parse(file_path, self.config)
        elif file_ext in [".mp3", ".wav"] and self.config.audio_parser:
            content_chunks = audio_parser.AudioParser().parse(file_path, self.config)
        elif file_ext in [".mp4", ".mov"] and self.config.video_parser:
            content_chunks = video_parser.VideoParser().parse(file_path, self.config)
        elif file_ext in [".jpg", ".jpeg", ".png"] and self.config.image_parser:
            content_chunks = image_parser.ImageParser().parse(file_path, self.config)
        else:
            logger.warning(f"No parser available for {file_path}, skipping.")
            return

        # -----------------------------
        # Create root prompt for this file (optional)
        # -----------------------------
        prompt = Prompt(text=f"Process file: {file_path.name}")
        self.registry.register_prompt(prompt)

        # -----------------------------
        # Register each chunk
        # -----------------------------
        for idx, chunk_text in enumerate(content_chunks):
            chunk_id = f"{file_path.stem}-c{idx+1}"
            chunk = UniversalFileChunk(chunk_id=chunk_id, root_id=file_path.stem)
            self.registry.register_chunk(chunk)

            chunk_result = chunk(
                content=chunk_text,
                prompt=prompt,
                file_path=str(file_path)
            )

            # Store chunk to storage
            self.storage.write_chunk(chunk_result)

            logger.info(f"Registered chunk {chunk_id} for file {file_path.name}")

    # -----------------------------
    # Export registry
    # -----------------------------
    def export_registry(self, path: Optional[str] = None) -> str:
        path = Path(path or self.persist_path or "prompt_chunk_registry.json")

        # If the path is a directory, auto-create default file
        if path.exists() and path.is_dir():
            path = path / "prompt_chunk_registry.json"

        # Ensure folder exists
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "prompts": [asdict(p) for p in self.prompts.values()],
            "chunks": [asdict(c) for c in self.chunks.values()]
        }

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

        return str(path)


# -----------------------------
# Example CLI execution
# -----------------------------
# if __name__ == "__main__":
#     crawler = VSMECrawler()
#     crawler.crawl()
#     crawler.export_registry()
