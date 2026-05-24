import time
from typing import List, Optional

from pymilvus import (
    connections,
    Collection,
    FieldSchema,
    CollectionSchema,
    DataType,
    utility,
)
from elasticsearch import Elasticsearch, helpers
from sentence_transformers import SentenceTransformer
import jieba

from ..core.config import settings
from .loader import DocumentLoader
from .splitter import LegalTextSplitter, TextChunk


class KnowledgeIndexer:
    """知识库向量化与入库"""

    def __init__(self):
        self.embedding_model: Optional[SentenceTransformer] = None
        self.es: Optional[Elasticsearch] = None
        self._article_index: dict = {}  # 法条编号倒排索引 {article_num: [chunk_id, ...]}

    def _get_embedding_model(self) -> SentenceTransformer:
        if self.embedding_model is None:
            self.embedding_model = SentenceTransformer(
                settings.embedding_model,
                device=settings.embedding_device,
            )
        return self.embedding_model

    def _get_es(self) -> Elasticsearch:
        if self.es is None:
            self.es = Elasticsearch(
                f"http://{settings.es_host}:{settings.es_port}"
            )
        return self.es

    def connect_milvus(self):
        connections.connect(
            alias="default",
            host=settings.milvus_host,
            port=settings.milvus_port,
        )

    def create_collection(self, drop_existing: bool = False):
        if drop_existing and utility.has_collection(settings.milvus_collection):
            utility.drop_collection(settings.milvus_collection)

        if utility.has_collection(settings.milvus_collection):
            return Collection(settings.milvus_collection)

        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=64, is_primary=True),
            FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=8192),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=settings.embedding_dim),
            FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="article_number", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="chunk_type", dtype=DataType.VARCHAR, max_length=32),
            FieldSchema(name="domain", dtype=DataType.VARCHAR, max_length=64),
        ]
        schema = CollectionSchema(fields, description="法律知识库")
        collection = Collection(settings.milvus_collection, schema)

        # 创建 IVF_FLAT 索引
        index_params = {
            "metric_type": "IP",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 1024},
        }
        collection.create_index("embedding", index_params)
        collection.load()
        return collection

    def create_es_index(self):
        es = self._get_es()
        mapping = {
            "settings": {
                "analysis": {
                    "analyzer": {
                        "legal_analyzer": {
                            "type": "custom",
                            "tokenizer": "jieba_tokenizer",
                        }
                    },
                    "tokenizer": {
                        "jieba_tokenizer": {
                            "type": "jieba",
                        }
                    }
                }
            },
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "content": {
                        "type": "text",
                        "analyzer": "legal_analyzer",
                    },
                    "source": {"type": "keyword"},
                    "article_number": {"type": "keyword"},
                    "chunk_type": {"type": "keyword"},
                    "domain": {"type": "keyword"},
                }
            },
        }
        if not es.indices.exists(index=settings.es_index):
            es.indices.create(index=settings.es_index, body=mapping)

    def index_document(self, file_path: str, domain: str = ""):
        """对单个文档进行 加载→分块→向量化→双路入库"""
        loader = DocumentLoader()
        splitter = LegalTextSplitter()

        doc = loader.load_file(file_path)
        chunks = splitter.split(doc.content, {**doc.metadata, "domain": domain})

        return self._index_chunks(chunks, doc.source_path, domain)

    def index_directory(self, dir_path: str, domain: str = ""):
        """批量索引目录下所有文档"""
        loader = DocumentLoader()
        splitter = LegalTextSplitter()

        total = 0
        for doc in loader.load_directory(dir_path):
            chunks = splitter.split(doc.content, {**doc.metadata, "domain": domain})
            self._index_chunks(chunks, doc.source_path, domain)
            total += len(chunks)
        return total

    def _index_chunks(self, chunks: List[TextChunk], source: str, domain: str) -> int:
        model = self._get_embedding_model()
        es = self._get_es()
        collection = Collection(settings.milvus_collection)

        milvus_entities = []
        es_actions = []

        for chunk in chunks:
            chunk_id = f"{source}:{chunk.chunk_index}"
            embedding = model.encode(chunk.content, normalize_embeddings=True)

            # Milvus 实体
            milvus_entities.append({
                "id": chunk_id,
                "content": chunk.content[:8192],
                "embedding": embedding.tolist(),
                "source": source,
                "article_number": chunk.metadata.get("article_number", ""),
                "chunk_type": chunk.metadata.get("chunk_type", ""),
                "domain": domain,
            })

            # ES 文档
            es_actions.append({
                "_index": settings.es_index,
                "_id": chunk_id,
                "_source": {
                    "chunk_id": chunk_id,
                    "content": chunk.content,
                    "source": source,
                    "article_number": chunk.metadata.get("article_number", ""),
                    "chunk_type": chunk.metadata.get("chunk_type", ""),
                    "domain": domain,
                },
            })

            # 法条倒排索引
            art_num = chunk.metadata.get("article_number", "")
            if art_num:
                if art_num not in self._article_index:
                    self._article_index[art_num] = []
                self._article_index[art_num].append(chunk_id)

        # 批量入库
        if milvus_entities:
            collection.insert(milvus_entities)
            collection.flush()

        if es_actions:
            helpers.bulk(es, es_actions)
            es.indices.refresh(index=settings.es_index)

        return len(milvus_entities)
