import fitz  # PyMuPDF
import re
import os
from typing import List

class MeyarDocParser:
    def __init__(self):
        self.exclude_patterns = [
            r"SIGNATURE:.*",
            r"NAME:.*",
            r"TITLE:.*",
            r"DATE:.*"
        ]

    def extract_text_from_pdf(self, file_bytes: bytes) -> str:
        """Extracts raw text from PDF bytes."""
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text()
        return text

    def clean_block(self, text: str) -> str:
        lines = text.split('\n')
        cleaned_lines = []
        for line in lines:
            if not any(re.match(pattern, line.strip(), re.IGNORECASE) for pattern in self.exclude_patterns):
                cleaned_lines.append(line)
        return "\n".join(cleaned_lines).strip()

    def get_smart_chunks(self, raw_text: str, chunk_size: int = 1000) -> List[str]:
        cleaned_text = self.clean_block(raw_text)
        paragraphs = cleaned_text.split('\n\n')
        chunks = []
        current_chunk = ""
        for para in paragraphs:
            if len(current_chunk) + len(para) < chunk_size:
                current_chunk += para + "\n\n"
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                current_chunk = para + "\n\n"
        if current_chunk:
            chunks.append(current_chunk.strip())
        return chunks