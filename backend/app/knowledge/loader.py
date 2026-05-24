import io
from pathlib import Path
from dataclasses import dataclass
from typing import Iterator

import fitz  # PyMuPDF
from docx import Document as DocxDocument


@dataclass
class LoadedDocument:
    """加载后的文档"""
    content: str
    metadata: dict
    source_path: str


class DocumentLoader:
    """法律文档加载器，支持 PDF、Word、TXT、Markdown"""

    def load_file(self, file_path: str) -> LoadedDocument:
        path = Path(file_path)
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            return self._load_pdf(file_path)
        elif suffix in (".docx", ".doc"):
            return self._load_docx(file_path)
        elif suffix in (".txt", ".md"):
            return self._load_txt(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {suffix}")

    def load_directory(self, dir_path: str) -> Iterator[LoadedDocument]:
        path = Path(dir_path)
        for f in path.rglob("*"):
            if f.suffix.lower() in (".pdf", ".docx", ".doc", ".txt", ".md"):
                yield self.load_file(str(f))

    def _load_pdf(self, file_path: str) -> LoadedDocument:
        doc = fitz.open(file_path)
        content_parts = []
        for page in doc:
            content_parts.append(page.get_text())
        doc.close()

        return LoadedDocument(
            content="\n".join(content_parts),
            metadata={
                "format": "pdf",
                "filename": Path(file_path).name,
                "pages": len(content_parts),
            },
            source_path=file_path,
        )

    def _load_docx(self, file_path: str) -> LoadedDocument:
        doc = DocxDocument(file_path)
        content_parts = [p.text for p in doc.paragraphs if p.text.strip()]

        return LoadedDocument(
            content="\n".join(content_parts),
            metadata={
                "format": "docx",
                "filename": Path(file_path).name,
            },
            source_path=file_path,
        )

    def _load_txt(self, file_path: str) -> LoadedDocument:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        return LoadedDocument(
            content=content,
            metadata={
                "format": "txt",
                "filename": Path(file_path).name,
            },
            source_path=file_path,
        )
