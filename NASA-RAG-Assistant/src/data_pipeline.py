from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SOURCES_FILE = DATA_DIR / "sources.json"


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving factual text, headings, and numbers."""
    text = unicodedata.normalize("NFKC", text).replace("\ufeff", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]

    cleaned_lines: list[str] = []
    previous_blank = False
    for line in lines:
        is_blank = not line
        if is_blank and previous_blank:
            continue
        cleaned_lines.append(line)
        previous_blank = is_blank

    return "\n".join(cleaned_lines).strip()


def load_local_documents() -> list[Document]:
    """Load the curated local Markdown corpus and attach trusted source metadata."""
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data folder was not found: {DATA_DIR}")

    if not SOURCES_FILE.exists():
        raise FileNotFoundError(f"Source registry was not found: {SOURCES_FILE}")

    source_registry = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
    documents: list[Document] = []

    for file_path in sorted(DATA_DIR.glob("*.md")):
        content = clean_text(file_path.read_text(encoding="utf-8"))
        if not content:
            continue

        source_info = source_registry.get(file_path.name, {})
        title = source_info.get("title") or file_path.stem.replace("_", " ").title()
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source_file": file_path.name,
                    "source_title": title,
                    "organization": source_info.get("organization", "Local project data"),
                    "source_url": source_info.get("url", ""),
                },
            )
        )

    if not documents:
        raise ValueError(f"No Markdown knowledge files were found in {DATA_DIR}")

    return documents


def split_documents(documents: Iterable[Document]) -> list[Document]:
    """Split the cleaned corpus into overlapping, searchable chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=850,
        chunk_overlap=140,
        separators=["\n## ", "\n# ", "\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    return splitter.split_documents(list(documents))
