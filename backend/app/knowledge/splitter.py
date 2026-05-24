import re
from dataclasses import dataclass, field
from typing import List


@dataclass
class TextChunk:
    """文本块"""
    content: str
    metadata: dict = field(default_factory=dict)
    chunk_index: int = 0


class LegalTextSplitter:
    """法律文档语义分块器"""

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str, metadata: dict = None) -> List[TextChunk]:
        """分块主入口：自动判断分块策略"""
        if self._is_statute(text):
            return self._split_by_article(text, metadata or {})
        return self._split_by_semantic(text, metadata or {})

    def _is_statute(self, text: str) -> bool:
        """判断是否为法条文本（含"第X条"模式）"""
        return bool(re.search(r"第[一二三四五六七八九十百千\d]+条", text))

    def _split_by_article(self, text: str, metadata: dict) -> List[TextChunk]:
        """按法条分块"""
        articles = re.split(r"(?=第[一二三四五六七八九十百千\d]+条)", text)
        chunks = []
        idx = 0
        for article in articles:
            article = article.strip()
            if not article:
                continue
            # 提取法条编号
            article_num = ""
            m = re.match(r"(第[一二三四五六七八九十百千\d]+条)", article)
            if m:
                article_num = m.group(1)

            chunks.append(TextChunk(
                content=article,
                metadata={
                    **metadata,
                    "chunk_type": "article",
                    "article_number": article_num,
                },
                chunk_index=idx,
            ))
            idx += 1
        return chunks

    def _split_by_semantic(self, text: str, metadata: dict) -> List[TextChunk]:
        """按语义段落分块，控制 chunk_size"""
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
        chunks = []
        current = ""
        idx = 0

        for para in paragraphs:
            if len(current) + len(para) + 1 <= self.chunk_size:
                current = (current + "\n" + para).strip()
            else:
                if current:
                    chunks.append(TextChunk(
                        content=current,
                        metadata={**metadata, "chunk_type": "semantic"},
                        chunk_index=idx,
                    ))
                    idx += 1
                # 如果单段超过 chunk_size，进一步切分
                if len(para) > self.chunk_size:
                    sub_chunks = self._split_long_paragraph(para, metadata, idx)
                    chunks.extend(sub_chunks)
                    idx += len(sub_chunks)
                else:
                    current = para

        if current:
            chunks.append(TextChunk(
                content=current,
                metadata={**metadata, "chunk_type": "semantic"},
                chunk_index=idx,
            ))

        return chunks

    def _split_long_paragraph(
        self, text: str, metadata: dict, start_idx: int
    ) -> List[TextChunk]:
        """长段落按句子切分"""
        sentences = re.split(r"(?<=[。！？])", text)
        chunks = []
        current = ""
        idx = start_idx

        for sent in sentences:
            if len(current) + len(sent) + 1 <= self.chunk_size:
                current += sent
            else:
                if current:
                    chunks.append(TextChunk(
                        content=current,
                        metadata={**metadata, "chunk_type": "semantic"},
                        chunk_index=idx,
                    ))
                    idx += 1
                current = sent
        if current:
            chunks.append(TextChunk(
                content=current,
                metadata={**metadata, "chunk_type": "semantic"},
                chunk_index=idx,
            ))
        return chunks
