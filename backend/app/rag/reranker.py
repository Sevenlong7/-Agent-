from typing import List, Optional
from FlagEmbedding import FlagReranker

from ..core.config import settings
from .retrieval import RetrievalResult


class Reranker:
    """BGE-Reranker 精排"""

    def __init__(self):
        self._model: Optional[FlagReranker] = None

    @property
    def model(self) -> FlagReranker:
        if self._model is None:
            self._model = FlagReranker(
                settings.reranker_model,
                use_fp16=(settings.reranker_device != "cpu"),
                device=settings.reranker_device,
            )
        return self._model

    def rerank(
        self, query: str, candidates: List[RetrievalResult], top_k: int = 10
    ) -> List[RetrievalResult]:
        """对候选集精排，返回 top_k"""
        if not candidates:
            return []

        pairs = [[query, c.content] for c in candidates]
        scores = self.model.compute_score(pairs)

        if isinstance(scores, float):
            scores = [scores]

        for i, score in enumerate(scores):
            candidates[i].score = float(score)

        candidates.sort(key=lambda x: x.score, reverse=True)
        return candidates[:top_k]
