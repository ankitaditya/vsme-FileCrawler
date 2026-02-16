"""
Image parser with OCR + region detection aligned to UniversalFileChunk v2 schema.
"""

import uuid
from pathlib import Path
from typing import Generator, List

from .base_parser import BaseParser
from ..models.chunk import UniversalFileChunk
from ..models.metadata import FileMetadata


# Optional dependencies
try:
    import cv2
except ImportError:
    cv2 = None

try:
    import pytesseract
except ImportError:
    pytesseract = None


class ImageParser(BaseParser):

    FILE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}

    def __init__(self, detect_regions: bool = True):
        self.detect_regions = detect_regions

    # -------------------------------------------------------------------------
    def parse(
        self,
        file_path: Path,
        metadata: FileMetadata
    ) -> Generator[UniversalFileChunk, None, None]:

        # Missing OCR / CV dependencies
        if cv2 is None or pytesseract is None:
            yield self._fallback(file_path, metadata)
            return

        image = cv2.imread(str(file_path))
        if image is None:
            yield self._invalid_image(file_path, metadata)
            return

        # ---------------------------------------------------------------------
        # LEVEL 0 — FULL IMAGE OCR (ROOT CHUNK)
        # ---------------------------------------------------------------------
        full_text = pytesseract.image_to_string(image)

        root_id = str(uuid.uuid4())

        root_chunk = UniversalFileChunk(
            chunk_id=root_id,
            root_id=root_id,
            parent_chunk_id=None,
            level=getattr(metadata, "level", 0),
            chunk_index=0,
            chunk_type="image",
            path=f"{root_id}",

            range=None,

            text_content=full_text.strip(),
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
                "image_height": image.shape[0],
                "image_width": image.shape[1],
                "regions_detected": self.detect_regions,
            },

            children=[],
            schema_version="v2",
        )

        yield root_chunk

        # ---------------------------------------------------------------------
        # LEVEL 1 — REGION CHUNKS
        # ---------------------------------------------------------------------
        if self.detect_regions:
            regions = self._extract_regions(image)

            for region_index, (x, y, w, h, text) in enumerate(regions):
                child_id = str(uuid.uuid4())

                region_chunk = UniversalFileChunk(
                    chunk_id=child_id,
                    root_id=root_id,
                    parent_chunk_id=root_id,
                    level=root_chunk.level + 1,
                    chunk_index=region_index,
                    chunk_type="region",
                    path=f"{root_id}/{region_index}",

                    range={
                        "bbox": {"x": x, "y": y, "width": w, "height": h}
                    },

                    text_content=text.strip(),
                    summary=None,
                    entities=[],
                    tags=[],
                    sensitive=False,

                    embedding_id=None,

                    chunk_metadata={
                        "region_index": region_index,
                        "bbox": {"x": x, "y": y, "width": w, "height": h},
                        "file_name": getattr(metadata, "file_name", None),
                        "file_type": getattr(metadata, "file_type", None),
                        "file_size": getattr(metadata, "file_size", None),
                        "file_path": str(file_path),
                    },

                    children=[],
                    schema_version="v2",
                )

                # Add to root children list
                root_chunk.children.append(child_id)

                yield region_chunk

    # -------------------------------------------------------------------------
    def _extract_regions(self, image) -> List[tuple]:
        """
        Returns detected text regions (x, y, w, h, text)
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        thresh = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            15,
            3
        )

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        dilated = cv2.dilate(thresh, kernel, iterations=2)

        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        regions = []

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)

            if w < 30 or h < 20:
                continue

            roi = image[y:y+h, x:x+w]
            text = pytesseract.image_to_string(roi)

            if text.strip():
                regions.append((x, y, w, h, text))

        return regions

    # -------------------------------------------------------------------------
    def _fallback(self, file_path: Path, metadata: FileMetadata) -> UniversalFileChunk:
        """
        Returned when OCR or CV libraries are missing.
        """

        content = (
            "[IMAGE PARSER WARNING]\n"
            "OpenCV (cv2) and/or pytesseract not installed.\n"
            "Install:\n"
            "   pip install opencv-python pytesseract\n"
            "OCR and region detection skipped."
        )

        chunk_id = str(uuid.uuid4())

        return UniversalFileChunk(
            chunk_id=chunk_id,
            root_id=chunk_id,
            parent_chunk_id=None,
            level=getattr(metadata, "level", 0),
            chunk_index=0,
            chunk_type="image",
            path=f"{chunk_id}",

            range=None,

            text_content=content,
            summary=None,
            entities=[],
            tags=["fallback", "ocr_unavailable"],
            sensitive=False,

            embedding_id=None,

            chunk_metadata={
                "file_name": getattr(metadata, "file_name", None),
                "file_type": getattr(metadata, "file_type", None),
                "file_size": getattr(metadata, "file_size", None),
                "file_path": str(file_path),
                "warning": "ocr_unavailable"
            },

            children=[],
            schema_version="v2",
        )

    # -------------------------------------------------------------------------
    def _invalid_image(self, file_path: Path, metadata: FileMetadata) -> UniversalFileChunk:
        """
        Returned when image cannot be loaded.
        """
        content = "[IMAGE PARSER ERROR] Unable to load image — file may be corrupted."

        chunk_id = str(uuid.uuid4())

        return UniversalFileChunk(
            chunk_id=chunk_id,
            root_id=chunk_id,
            parent_chunk_id=None,
            level=getattr(metadata, "level", 0),
            chunk_index=0,
            chunk_type="image",
            path=f"{chunk_id}",

            range=None,

            text_content=content,
            summary=None,
            entities=[],
            tags=["invalid-image"],
            sensitive=False,

            embedding_id=None,

            chunk_metadata={
                "error": "invalid_image",
                "file_name": getattr(metadata, "file_name", None),
                "file_type": getattr(metadata, "file_type", None),
                "file_size": getattr(metadata, "file_size", None),
                "file_path": str(file_path),
            },

            children=[],
            schema_version="v2",
        )
