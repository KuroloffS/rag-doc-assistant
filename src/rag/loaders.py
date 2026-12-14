"""Read documents from disk into sections that remember where they came from.

Supported: .md / .markdown (split by headings), .pdf (one section per page),
.html / .htm (visible text), .txt.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf", ".html", ".htm"}
HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Section:
    text: str
    source: str  # file name, shown in citations
    page: int | None = None  # PDF page number (1-based)
    title: str | None = None  # Markdown heading or HTML title


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_markdown(path: Path) -> list[Section]:
    sections: list[Section] = []
    doc_title, title, lines = None, None, []

    def flush() -> None:
        body = clean_text("\n".join(lines))
        if body:
            label = f"{doc_title} / {title}" if doc_title and title else (title or doc_title)
            sections.append(Section(text=body, source=path.name, title=label))

    for line in path.read_text(encoding="utf-8").splitlines():
        match = HEADING.match(line)
        if match:
            flush()
            lines = []
            level, heading = len(match.group(1)), match.group(2).strip()
            if level == 1:
                doc_title = heading
                title = None
            else:
                title = heading
        else:
            lines.append(line)
    flush()
    return sections


def load_pdf(path: Path) -> list[Section]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    sections = []
    for number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            sections.append(Section(text=text, source=path.name, page=number))
    return sections


def load_html(path: Path) -> list[Section]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else None
    text = clean_text(soup.get_text("\n"))
    return [Section(text=text, source=path.name, title=title)] if text else []


def load_text(path: Path) -> list[Section]:
    text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
    return [Section(text=text, source=path.name)] if text else []


def load_documents(docs_dir: str | Path) -> list[Section]:
    docs_dir = Path(docs_dir)
    if not docs_dir.exists():
        raise FileNotFoundError(f"Document folder {docs_dir} does not exist")
    loaders = {
        ".md": load_markdown,
        ".markdown": load_markdown,
        ".pdf": load_pdf,
        ".html": load_html,
        ".htm": load_html,
        ".txt": load_text,
    }
    sections: list[Section] = []
    for path in sorted(docs_dir.rglob("*")):
        suffix = path.suffix.lower()
        if path.is_file() and suffix in SUPPORTED_SUFFIXES:
            sections.extend(loaders[suffix](path))
    return sections
