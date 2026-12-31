"""Unit tests for document parsing and recursive character chunking."""
import pytest
from pathlib import Path
from src.ingestion import FinancialDocumentIngestor, DocumentChunk

def test_recursive_split_text():
    ingestor = FinancialDocumentIngestor(chunk_size=100, chunk_overlap=20)
    sample_text = (
        "Apple Inc. reported record revenue of $391.04 billion for fiscal year 2024.\n\n"
        "Services revenue reached an all-time high of $96.17 billion, up 12.9% year-over-year.\n\n"
        "Gross margin expanded to 46.2% driven by operational efficiencies."
    )
    chunks = ingestor.recursive_split_text(sample_text, source_name="test_10k.txt")
    
    assert len(chunks) > 0
    assert all(isinstance(c, DocumentChunk) for c in chunks)
    assert all(c.metadata["source"] == "test_10k.txt" for c in chunks)
    assert all("chunk_id" in c.metadata for c in chunks)

def test_empty_text_ingestion():
    ingestor = FinancialDocumentIngestor(chunk_size=100, chunk_overlap=20)
    chunks = ingestor.recursive_split_text("", source_name="empty.txt")
    assert len(chunks) == 0

def test_chunk_metadata_properties():
    ingestor = FinancialDocumentIngestor(chunk_size=200, chunk_overlap=40)
    sample_text = "Net income was $93.74 billion, compared to $96.99 billion in the prior year."
    chunks = ingestor.recursive_split_text(sample_text, source_name="income_statement.txt")
    
    assert len(chunks) == 1
    assert chunks[0].metadata["word_count"] > 5
    assert chunks[0].metadata["char_length"] == len(sample_text.strip())
