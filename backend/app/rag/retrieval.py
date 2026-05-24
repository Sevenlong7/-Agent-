import asyncio
from typing import List, Dict
from dataclasses import dataclass

from pymilvus import Collection
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer

from ..core.config import settings


@dataclass
class RetrievalResult:
    """检索结果"""
    chunk_id: str
    content: str
    score: float
    source: str
    article_number: str
    route: str  # dense / sparse / exact


class MultiRouteRetriever:
    """多路并行召回: Dense + Sparse + Exact"""

    def __init__(self):
        self._model: SentenceTransformer | None = None
        self._es: Elasticsearch | None = None
        self._collection: Collection | None = None
        self._article_index: dict = {}

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(
                settings.embedding_model,
                device=settings.embedding_device,
            )
        return self._model

    @property
    def es(self) -> Elasticsearch:
        if self._es is None:
            self._es = Elasticsearch(
                f"http://{settings.es_host}:{settings.es_port}"
            )
        return self._es

    @property
    def collection(self) -> Collection:
        if self._collection is None:
            from pymilvus import connections
            connections.connect(
                alias="default",
                host=settings.milvus_host,
                port=settings.milvus_port,
            )
            self._collection = Collection(settings.milvus_collection)
        return self._collection

    async def retrieve_all(
        self, query: str, rewrite: str, hyde_text: str, top_k: int = 50
    ) -> List[RetrievalResult]:
        """并行执行三路召回"""
        results = await asyncio.gather(
            self._dense_retrieve(hyde_text, top_k),
            self._sparse_retrieve(rewrite, top_k=30),
            self._exact_retrieve(query, top_k=10),
        )

        all_results = []
        for route_results in results:
            all_results.extend(route_results)
        return all_results

    async def _dense_retrieve(self, query_text: str, top_k: int = 50) -> List[RetrievalResult]:
        """Dense向量检索 (Milvus)"""
        embedding = self.model.encode(query_text, normalize_embeddings=True)

        search_params = {"metric_type": "IP", "params": {"nprobe": 16}}
        results = self.collection.search(
            data=[embedding.tolist()],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            output_fields=["content", "source", "article_number"],
        )

        items = []
        for hits in results:
            for hit in hits:
                items.append(RetrievalResult(
                    chunk_id=hit.id,
                    content=hit.entity.get("content", ""),
                    score=hit.score,
                    source=hit.entity.get("source", ""),
                    article_number=hit.entity.get("article_number", ""),
                    route="dense",
                ))
        return items

    async def _sparse_retrieve(self, query_text: str, top_k: int = 30) -> List[RetrievalResult]:
        """Sparse关键词检索 (ES BM25)"""
        try:
            response = self.es.search(
                index=settings.es_index,
                body={
                    "query": {
                        "multi_match": {
                            "query": query_text,
                            "fields": ["content^2", "article_number^3"],
                        }
                    },
                    "size": top_k,
                },
            )
        except Exception:
            return []

        items = []
        for hit in response["hits"]["hits"]:
            src = hit["_source"]
            items.append(RetrievalResult(
                chunk_id=src.get("chunk_id", hit["_id"]),
                content=src.get("content", ""),
                score=hit["_score"] or 0.0,
                source=src.get("source", ""),
                article_number=src.get("article_number", ""),
                route="sparse",
            ))
        return items

    async def _exact_retrieve(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """精确匹配法条编号"""
        import re
        pattern = r"第[一二三四五六七八九十百千\d]+条"
        matches = re.findall(pattern, query)

        items = []
        for art_num in matches:
            try:
                response = self.es.search(
                    index=settings.es_index,
                    body={
                        "query": {
                            "term": {"article_number": art_num}
                        },
                        "size": top_k,
                    },
                )
                for hit in response["hits"]["hits"]:
                    src = hit["_source"]
                    items.append(RetrievalResult(
                        chunk_id=src.get("chunk_id", hit["_id"]),
                        content=src.get("content", ""),
                        score=1.0,  # 精确匹配给满分
                        source=src.get("source", ""),
                        article_number=art_num,
                        route="exact",
                    ))
            except Exception:
                continue
        return items
