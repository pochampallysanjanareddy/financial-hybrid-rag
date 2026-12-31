"""Document ingestion, parsing, and semantic chunking for financial texts."""
import os
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from pypdf import PdfReader

class DocumentChunk:
    """Represents a discrete text chunk with associated document metadata."""
    def __init__(self, content: str, metadata: Dict[str, Any]):
        self.content = content
        self.metadata = metadata

    def __repr__(self) -> str:
        doc = self.metadata.get("source", "unknown")
        idx = self.metadata.get("chunk_id", 0)
        return f"<DocumentChunk doc={doc} chunk_id={idx} length={len(self.content)}>"


class FinancialDocumentIngestor:
    """Handles financial PDF/Text extraction and recursive semantic chunking."""
    
    def __init__(self, chunk_size: int = 600, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def load_pdf(self, file_path: str | Path) -> str:
        """Extracts text content from a PDF file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")
        
        reader = PdfReader(str(path))
        text_pages = []
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            # Clean non-standard whitespaces
            page_text = re.sub(r'[ \t]+', ' ', page_text)
            text_pages.append(page_text)
            
        return "\n\n".join(text_pages)

    def load_text(self, file_path: str | Path) -> str:
        """Reads plain text / markdown file."""
        path = Path(file_path)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    def recursive_split_text(self, text: str, source_name: str = "document") -> List[DocumentChunk]:
        """
        Splits text into chunks preserving semantic paragraph boundaries.
        Separators: ['\\n\\n', '\\n', '. ', ' ']
        """
        if not text.strip():
            return []

        separators = ["\n\n", "\n", ". ", " ", ""]
        raw_chunks = self._split_recursive(text, separators, self.chunk_size, self.chunk_overlap)
        
        document_chunks = []
        for idx, chunk_text in enumerate(raw_chunks):
            cleaned = chunk_text.strip()
            if not cleaned:
                continue
            metadata = {
                "source": source_name,
                "chunk_id": idx,
                "char_length": len(cleaned),
                "word_count": len(cleaned.split()),
            }
            document_chunks.append(DocumentChunk(content=cleaned, metadata=metadata))
            
        return document_chunks

    def _split_recursive(self, text: str, separators: List[str], chunk_size: int, chunk_overlap: int) -> List[str]:
        final_chunks = []
        separator = separators[-1]
        for s in separators:
            if s == "" or s in text:
                separator = s
                break

        splits = text.split(separator) if separator != "" else list(text)
        current_chunk = []
        current_length = 0

        for piece in splits:
            piece_len = len(piece) + len(separator)
            if current_length + piece_len > chunk_size and current_chunk:
                merged = separator.join(current_chunk)
                if len(merged) > chunk_size and len(separators) > 1:
                    # Recurse with finer separator
                    sub_chunks = self._split_recursive(merged, separators[1:], chunk_size, chunk_overlap)
                    final_chunks.extend(sub_chunks)
                else:
                    final_chunks.append(merged)
                
                # Maintain overlap
                overlap_chunk = []
                overlap_len = 0
                for prev in reversed(current_chunk):
                    if overlap_len + len(prev) <= chunk_overlap:
                        overlap_chunk.insert(0, prev)
                        overlap_len += len(prev)
                    else:
                        break
                current_chunk = overlap_chunk
                current_length = sum(len(p) + len(separator) for p in current_chunk)

            current_chunk.append(piece)
            current_length += piece_len

        if current_chunk:
            final_chunks.append(separator.join(current_chunk))

        return final_chunks

    def ingest_file(self, file_path: str | Path) -> List[DocumentChunk]:
        """Ingests a file (PDF or TXT) and returns chunked documents."""
        path = Path(file_path)
        if path.suffix.lower() == ".pdf":
            content = self.load_pdf(path)
        else:
            content = self.load_text(path)
        return self.recursive_split_text(content, source_name=path.name)
