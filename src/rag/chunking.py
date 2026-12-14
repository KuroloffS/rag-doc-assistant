"""Split sections into overlapping chunks small enough to embed and to cite."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.loaders import Section


@dataclass
class Chunk:
    id: str  # stable UUID, also used as the Qdrant point id
    text: str
    source: str
    page: int | None = None
    title: str | None = None

    @property
    def search_text(self) -> str:
        """Text used for embedding and keyword search.

        Prepending the section title ("contextual chunk header") helps retrieval:
        a chunk that says "the fee is $40" now also mentions "International wires".
        """
        return f"{self.title}\n{self.text}" if self.title else self.text

    @property
    def citation_label(self) -> str:
        label = self.source
        if self.page:
            label += f", page {self.page}"
        if self.title:
            label += f" ({self.title})"
        return label

    def to_dict(self) -> dict:
        return asdict(self)


def chunk_sections(sections: list[Section], chunk_size: int = 800, chunk_overlap: int = 120) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for section in sections:
        for i, piece in enumerate(splitter.split_text(section.text)):
            key = f"{section.source}|{section.page}|{section.title}|{i}|{piece}"
            chunks.append(
                Chunk(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, key)),
                    text=piece,
                    source=section.source,
                    page=section.page,
                    title=section.title,
                )
            )
    return chunks
