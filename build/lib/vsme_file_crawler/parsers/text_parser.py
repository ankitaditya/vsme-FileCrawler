"""
text_parser.py
-----------------------------------------
Parser for .txt and .docx text-based files.

Hierarchy:
    Level 1 = Sections
    Level 2 = Paragraphs
    Level 3 = Sentences
"""

from __future__ import annotations

import re
from typing import List
from pathlib import Path

from docx import Document
from openpyxl import load_workbook


from vsme_file_crawler.parsers.base_parser import BaseParser
from vsme_file_crawler.models.chunk import UniversalFileChunk


class TextParser(BaseParser):

    supported_extensions = ["txt", "md", "log", "csv", "docx", "xlsx"]

    # ------------------------------------------------------------------
    def parse(self, file_path: str, root_id: str) -> List[UniversalFileChunk]:
        ext = Path(file_path).suffix.lower().lstrip(".")

        if ext == "docx":
            return self._parse_docx(file_path, root_id)
        if ext == "xlsx":
            return self._parse_xlsx(file_path, root_id)

        return self._parse_text_file(file_path, root_id)

    # ==================================================================
    # TEXT FILE PARSER (.txt, .md, .log, .csv)
    # ==================================================================
    def _parse_text_file(self, file_path: str, root_id: str) -> List[UniversalFileChunk]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        sections = self._split_into_sections(content)
        all_chunks: List[UniversalFileChunk] = []

        for sec_idx, section_text in enumerate(sections):
            sec_chunk = self._create_section_chunk(
                text=section_text,
                root_id=root_id,
                index=sec_idx,
                prefix="txt-sec",
            )

            paragraph_chunks = self._create_paragraph_chunks(
                section_text=section_text,
                root_id=root_id,
                parent_chunk=sec_chunk,
            )

            for p in paragraph_chunks:
                sec_chunk.add_child(p.chunk_id)

            all_chunks.append(sec_chunk)
            all_chunks.extend(paragraph_chunks)

        return all_chunks

    # ==================================================================
    # DOCX PARSER
    # ==================================================================
    def _parse_docx(self, file_path: str, root_id: str) -> List[UniversalFileChunk]:
        doc = Document(file_path)

        all_chunks: List[UniversalFileChunk] = []
        current_section_text: List[str] = []
        section_index = 0
        current_section_chunk: UniversalFileChunk | None = None

        def flush_section():
            nonlocal section_index, current_section_text, current_section_chunk

            if not current_section_text:
                return

            section_text = "\n".join(current_section_text).strip()
            sec_chunk = self._create_section_chunk(
                text=section_text,
                root_id=root_id,
                index=section_index,
                prefix="docx-sec",
            )

            paragraph_chunks = self._create_paragraph_chunks(
                section_text=section_text,
                root_id=root_id,
                parent_chunk=sec_chunk,
            )

            for p in paragraph_chunks:
                sec_chunk.add_child(p.chunk_id)

            all_chunks.append(sec_chunk)
            all_chunks.extend(paragraph_chunks)

            section_index += 1
            current_section_text = []
            current_section_chunk = None

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue

            is_heading = para.style and para.style.name.startswith("Heading")

            if is_heading:
                flush_section()
                current_section_text.append(text)
            else:
                current_section_text.append(text)

        flush_section()
        return all_chunks
    
    def _parse_xlsx(self, file_path: str, root_id: str) -> List[UniversalFileChunk]:
        wb = load_workbook(file_path, data_only=True)
        all_chunks: List[UniversalFileChunk] = []
        sheet_index = 0

        for sheet in wb.worksheets:
            rows_text: List[str] = []

            for row in sheet.iter_rows(values_only=True):
                cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
                if cells:
                    rows_text.append(" | ".join(cells))

            if not rows_text:
                continue

            section_text = f"Sheet: {sheet.title}\n" + "\n".join(rows_text)

            sec_chunk = self._create_section_chunk(
                text=section_text,
                root_id=root_id,
                index=sheet_index,
                prefix="xlsx-sec",
            )

            paragraph_chunks = self._create_xlsx_row_chunks(
                sheet=sheet,
                root_id=root_id,
                parent_chunk=sec_chunk,
            )

            for p in paragraph_chunks:
                sec_chunk.add_child(p.chunk_id)

            all_chunks.append(sec_chunk)
            all_chunks.extend(paragraph_chunks)

            sheet_index += 1

        return all_chunks

    # ==================================================================
    # SECTION CREATION (LEVEL 1)
    # ==================================================================
    def _create_section_chunk(
        self,
        text: str,
        root_id: str,
        index: int,
        prefix: str,
    ) -> UniversalFileChunk:

        chunk_id = self.generate_chunk_id(prefix)
        path = self.build_path("0", index)

        return self.make_chunk(
            chunk_id=chunk_id,
            root_id=root_id,
            parent_chunk_id=None,
            level=1,
            index=index,
            chunk_type="text",
            path=path,
            text_content=text.strip(),
            summary=None,
        )
    
    def _create_xlsx_row_chunks(
    self,
    sheet,
    root_id: str,
    parent_chunk: UniversalFileChunk,
) -> List[UniversalFileChunk]:

        chunks: List[UniversalFileChunk] = []
        row_index = 0

        for row in sheet.iter_rows(values_only=True):
            cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
            if not cells:
                continue

            row_text = " | ".join(cells)
            row_chunk_id = self.generate_chunk_id("xlsx-row")
            row_path = self.build_path(parent_chunk.path, row_index)

            row_chunk = self.make_chunk(
                chunk_id=row_chunk_id,
                root_id=root_id,
                parent_chunk_id=parent_chunk.chunk_id,
                level=2,
                index=row_index,
                chunk_type="row",
                path=row_path,
                text_content=row_text,
            )

            # Level 3 – cells
            for col_idx, cell in enumerate(cells):
                cell_chunk_id = self.generate_chunk_id("xlsx-cell")
                cell_path = self.build_path(row_path, col_idx)

                cell_chunk = self.make_chunk(
                    chunk_id=cell_chunk_id,
                    root_id=root_id,
                    parent_chunk_id=row_chunk.chunk_id,
                    level=3,
                    index=col_idx,
                    chunk_type="cell",
                    path=cell_path,
                    text_content=cell,
                )

                row_chunk.add_child(cell_chunk.chunk_id)
                chunks.append(cell_chunk)

            chunks.append(row_chunk)
            row_index += 1

        return chunks

    # ==================================================================
    # LEVEL 1 LOGIC (TEXT FILES)
    # ==================================================================
    def _split_into_sections(self, text: str) -> List[str]:
        raw_sections = re.split(r"\n\s*\n+", text)
        return [s for s in raw_sections if s.strip()]

    # ==================================================================
    # LEVEL 2 (PARAGRAPHS)
    # ==================================================================
    def _create_paragraph_chunks(
        self,
        section_text: str,
        root_id: str,
        parent_chunk: UniversalFileChunk,
    ) -> List[UniversalFileChunk]:

        paragraphs = [p for p in section_text.split("\n") if p.strip()]
        chunks: List[UniversalFileChunk] = []

        for idx, ptext in enumerate(paragraphs):
            p_chunk_id = self.generate_chunk_id("txt-para")
            path = self.build_path(parent_chunk.path, idx)

            p_chunk = self.make_chunk(
                chunk_id=p_chunk_id,
                root_id=root_id,
                parent_chunk_id=parent_chunk.chunk_id,
                level=2,
                index=idx,
                chunk_type="paragraph",
                path=path,
                text_content=ptext.strip(),
            )

            sentence_chunks = self._create_sentence_chunks(
                paragraph_text=ptext,
                root_id=root_id,
                parent_chunk=p_chunk,
            )

            for sc in sentence_chunks:
                p_chunk.add_child(sc.chunk_id)

            chunks.append(p_chunk)
            chunks.extend(sentence_chunks)

        return chunks

    # ==================================================================
    # LEVEL 3 (SENTENCES)
    # ==================================================================
    def _create_sentence_chunks(
        self,
        paragraph_text: str,
        root_id: str,
        parent_chunk: UniversalFileChunk,
    ) -> List[UniversalFileChunk]:

        sentences = self._split_into_sentences(paragraph_text)
        chunks: List[UniversalFileChunk] = []

        for idx, sentence in enumerate(sentences):
            s_chunk_id = self.generate_chunk_id("txt-sent")
            path = self.build_path(parent_chunk.path, idx)

            chunks.append(
                self.make_chunk(
                    chunk_id=s_chunk_id,
                    root_id=root_id,
                    parent_chunk_id=parent_chunk.chunk_id,
                    level=3,
                    index=idx,
                    chunk_type="sentence",
                    path=path,
                    text_content=sentence.strip(),
                )
            )

        return chunks

    # ------------------------------------------------------------------
    @staticmethod
    def _split_into_sentences(text: str) -> List[str]:
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return [p for p in parts if p.strip()]
