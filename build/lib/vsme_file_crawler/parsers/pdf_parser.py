import uuid
from pathlib import Path
from typing import Generator, Optional

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    from PIL import Image
    import pytesseract
except ImportError:
    pytesseract = None
    Image = None

from vsme_file_crawler.parsers.base_parser import BaseParser
from vsme_file_crawler.models.chunk import UniversalFileChunk
from vsme_file_crawler.models.metadata import FileMetadata, RangeMetadata


class PDFParser(BaseParser):

    FILE_EXTENSIONS = {".pdf"}

    def __init__(self, hierarchical: bool = True):
        self.hierarchical = hierarchical

    def parse(self, file_path: Path, metadata: FileMetadata) -> Generator[UniversalFileChunk, None, None]:
        """
        Parse a PDF and yield:
        - raw text chunks
        - OCR text chunks (text inside images)
        """

        if pdfplumber is None:
            yield self._fallback_chunk(file_path, metadata)
            return

        with pdfplumber.open(str(file_path)) as pdf:
            total_pages = len(pdf.pages)

            for page_index, page in enumerate(pdf.pages):
                page_number = page_index + 1

                # -------------------------------
                # 1. Extract Normal Text Layer
                # -------------------------------
                text = page.extract_text() or ""

                if text.strip():
                    yield self._build_text_chunk(
                        file_path=file_path,
                        metadata=metadata,
                        text=text,
                        page_index=page_index,
                        page_number=page_number,
                        total_pages=total_pages
                    )

                # -------------------------------
                # 2. OCR — Extract Text From Images
                # -------------------------------
                if pytesseract and Image:
                    try:
                        pil_image = page.to_image(resolution=300).original
                        ocr_text = pytesseract.image_to_string(pil_image)

                        if ocr_text.strip():
                            yield self._build_ocr_chunk(
                                file_path=file_path,
                                metadata=metadata,
                                ocr_text=ocr_text,
                                page_index=page_index,
                                page_number=page_number,
                                total_pages=total_pages
                            )
                    except Exception as e:
                        # silent fallback for OCR issues
                        pass

    # -----------------------------------------------------------------
    # Build text chunk (normal PDF text)
    # -----------------------------------------------------------------
    def _build_text_chunk(self, file_path, metadata, text, page_index, page_number, total_pages):

        return UniversalFileChunk(
            chunk_id=str(uuid.uuid4()),
            root_id=str(file_path),
            parent_chunk_id=None,
            level=getattr(metadata, "level", 0),
            chunk_index=page_index,
            chunk_type="text",
            path=f"{file_path}/text/{page_index}",

            range={
                "page_start":page_number,
                "page_end":page_number
            },

            text_content=text,
            summary=None,
            entities=[],
            tags=["pdf", "text"],
            sensitive=False,

            embedding_id=None,

            chunk_metadata={
                "page_number": page_number,
                "total_pages": total_pages,
                "file_name": metadata.file_name,
                "file_type": metadata.file_type,
                "file_size": metadata.file_size,
                "file_path": str(file_path),
                "extraction_type": "text",
            },

            children=[],
            schema_version="v2",
        )

    # -----------------------------------------------------------------
    # Build OCR chunk (text extracted from page images)
    # -----------------------------------------------------------------
    def _build_ocr_chunk(self, file_path, metadata, ocr_text, page_index, page_number, total_pages):

        return UniversalFileChunk(
            chunk_id=str(uuid.uuid4()),
            root_id=str(file_path),
            parent_chunk_id=None,
            level=getattr(metadata, "level", 0),
            chunk_index=page_index,
            chunk_type="text",
            path=f"{file_path}/ocr/{page_index}",

            range={
                "page_start":page_number,
                "page_end":page_number
            },

            text_content=ocr_text,
            summary=None,
            entities=[],
            tags=["pdf", "ocr", "image_text"],
            sensitive=False,

            embedding_id=None,

            chunk_metadata={
                "page_number": page_number,
                "total_pages": total_pages,
                "file_name": metadata.file_name,
                "file_type": metadata.file_type,
                "file_size": metadata.file_size,
                "file_path": str(file_path),
                "extraction_type": "ocr",
            },

            children=[],
            schema_version="v2",
        )

    # -----------------------------------------------------------------
    # Fallback if pdfplumber is missing
    # -----------------------------------------------------------------
    def _fallback_chunk(self, file_path: Path, metadata: FileMetadata) -> UniversalFileChunk:

        warning_text = (
            "[PDF PARSER WARNING]\n"
            "pdfplumber is not installed.\n"
            "Install using:\n"
            "   pip install pdfplumber\n"
            "OCR may also require: pip install pytesseract pillow\n"
            "No text could be extracted from this PDF."
        )

        return UniversalFileChunk(
            chunk_id=str(uuid.uuid4()),
            root_id=str(file_path),
            parent_chunk_id=None,
            level=getattr(metadata, "level", 0),
            chunk_index=0,
            chunk_type="text",
            path=f"{file_path}/0",

            range=None,

            text_content=warning_text,
            summary=None,
            entities=[],
            tags=["fallback", "pdfplumber-missing"],
            sensitive=False,

            embedding_id=None,

            chunk_metadata={
                "file_name": metadata.file_name,
                "file_type": metadata.file_type,
                "file_size": metadata.file_size,
                "file_path": str(file_path),
                "parser_warning": "pdfplumber_not_installed",
            },

            children=[],
            schema_version="v2",
        )
