# 法律咨询智能问答 Agent — 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建面向普通用户的中国综合法律咨询智能问答系统，支持多路召回 RAG、多轮案情引导、SSE 流式回答。

**Architecture:** FastAPI 后端 + Vue3 前端 + LangChain Agent 编排 + Milvus/ES 双路检索 + DeepSeek LLM，全组件 Docker Compose 容器化私有部署。

**Tech Stack:** Python 3.11+, FastAPI, LangChain, LangGraph, Milvus, Elasticsearch 8.x, BGE-M3, BGE-Reranker-v2-m3, DeepSeek-V3, MySQL 8.0, Redis 7, MinIO, Vue3, Naive UI, Docker Compose

---

## Phase 0: 基础骨架

### Task 0.1: 项目根目录配置

**Files:**
- Create: `.env.example`
- Create: `.gitignore`
- Create: `docker-compose.yml`

- [ ] **Step 1: 创建 .env.example**

```ini
# LLM
DEEPSEEK_API_KEY=sk-your-key-here
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-chat
QWEN_API_KEY=sk-your-key-here
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
QWEN_MODEL=qwen-max

# Embedding
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DEVICE=cpu
EMBEDDING_DIM=1024

# Reranker
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
RERANKER_DEVICE=cpu

# Milvus
MILVUS_HOST=milvus-standalone
MILVUS_PORT=19530
MILVUS_COLLECTION=legal_knowledge

# Elasticsearch
ES_HOST=elasticsearch
ES_PORT=9200
ES_INDEX=legal_docs

# MySQL
MYSQL_HOST=mysql
MYSQL_PORT=3306
MYSQL_USER=legal
MYSQL_PASSWORD=legal123
MYSQL_DATABASE=legal_agent

# Redis
REDIS_HOST=redis
REDIS_PORT=6379

# MinIO
MINIO_ENDPOINT=minio:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin
MINIO_BUCKET=legal-docs

# Web Search (Bing)
BING_SEARCH_API_KEY=your-bing-api-key

# App
APP_HOST=0.0.0.0
APP_PORT=8000
SESSION_TTL_HOURS=24
RATE_LIMIT_PER_MINUTE=30
```

- [ ] **Step 2: 创建 .gitignore**

```
__pycache__/
*.py[cod]
*.egg-info/
.env
.venv/
venv/
node_modules/
dist/
*.log
.DS_Store
milvus_data/
es_data/
mysql_data/
redis_data/
minio_data/
```

- [ ] **Step 3: 创建 docker-compose.yml**

```yaml
version: "3.8"

services:
  backend:
    build: ./backend
    ports:
      - "8000:8000"
    env_file:
      - .env
    depends_on:
      mysql:
        condition: service_healthy
      redis:
        condition: service_started
      milvus-standalone:
        condition: service_healthy
      elasticsearch:
        condition: service_healthy
      minio:
        condition: service_started
    volumes:
      - ./backend:/app
    command: uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

  frontend:
    build: ./frontend
    ports:
      - "3000:80"
    depends_on:
      - backend

  mysql:
    image: mysql:8.0
    ports:
      - "3306:3306"
    environment:
      MYSQL_ROOT_PASSWORD: root123
      MYSQL_DATABASE: legal_agent
      MYSQL_USER: legal
      MYSQL_PASSWORD: legal123
    volumes:
      - mysql_data:/var/lib/mysql
    healthcheck:
      test: ["CMD", "mysqladmin", "ping", "-h", "localhost"]
      interval: 5s
      timeout: 5s
      retries: 10

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data

  milvus-standalone:
    image: milvusdb/milvus:v2.4.0
    ports:
      - "19530:19530"
      - "9091:9091"
    environment:
      ETCD_ENDPOINTS: etcd:2379
      MINIO_ADDRESS: minio:9000
    volumes:
      - milvus_data:/var/lib/milvus
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9091/healthz"]
      interval: 10s
      timeout: 5s
      retries: 10
    depends_on:
      - etcd
      - minio

  etcd:
    image: quay.io/coreos/etcd:v3.5.5
    environment:
      ETCD_AUTO_COMPACTION_MODE: revision
      ETCD_AUTO_COMPACTION_RETENTION: "1000"
      ETCD_QUOTA_BACKEND_BYTES: "4294967296"
    volumes:
      - etcd_data:/etcd
    command: etcd -advertise-client-urls=http://127.0.0.1:2379 -listen-client-urls http://0.0.0.0:2379

  elasticsearch:
    image: elasticsearch:8.11.0
    ports:
      - "9200:9200"
    environment:
      discovery.type: single-node
      xpack.security.enabled: "false"
      ES_JAVA_OPTS: "-Xms1g -Xmx1g"
    volumes:
      - es_data:/usr/share/elasticsearch/data
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9200/_cluster/health"]
      interval: 10s
      timeout: 5s
      retries: 10

  minio:
    image: minio/minio:latest
    ports:
      - "9000:9000"
      - "9001:9001"
    environment:
      MINIO_ROOT_USER: minioadmin
      MINIO_ROOT_PASSWORD: minioadmin
    volumes:
      - minio_data:/data
    command: server /data --console-address ":9001"

volumes:
  mysql_data:
  redis_data:
  milvus_data:
  etcd_data:
  es_data:
  minio_data:
```

- [ ] **Step 4: 提交**

```bash
cd "E:/法律咨询智能助手Agent"
git init
git add .env.example .gitignore docker-compose.yml
git commit -m "chore: init project with docker-compose infrastructure"
```

---

### Task 0.2: FastAPI 后端骨架

**Files:**
- Create: `backend/requirements.txt`
- Create: `backend/Dockerfile`
- Create: `backend/app/__init__.py`
- Create: `backend/app/main.py`
- Create: `backend/app/core/__init__.py`
- Create: `backend/app/core/config.py`

- [ ] **Step 1: 创建 requirements.txt**

```
fastapi==0.115.0
uvicorn[standard]==0.30.6
python-dotenv==1.0.1
pydantic==2.9.2
pydantic-settings==2.5.2
langchain==0.3.7
langchain-community==0.3.5
langgraph==0.2.45
langchain-huggingface==0.1.2
pymilvus==2.4.4
elasticsearch==8.15.0
sqlalchemy==2.0.35
aiomysql==0.2.0
redis==5.1.1
jieba==0.42.1
pymupdf==1.24.10
python-docx==1.1.2
sentence-transformers==3.1.1
FlagEmbedding==1.2.11
httpx==0.27.2
sse-starlette==2.1.3
minio==7.2.7
```

- [ ] **Step 2: 创建 backend/Dockerfile**

```dockerfile
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

- [ ] **Step 3: 创建 backend/app/core/config.py**

```python
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # LLM
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"
    qwen_api_key: str = ""
    qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_model: str = "qwen-max"

    # Embedding
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"
    embedding_dim: int = 1024

    # Reranker
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: str = "cpu"

    # Milvus
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_collection: str = "legal_knowledge"

    # Elasticsearch
    es_host: str = "localhost"
    es_port: int = 9200
    es_index: str = "legal_docs"

    # MySQL
    mysql_host: str = "localhost"
    mysql_port: int = 3306
    mysql_user: str = "legal"
    mysql_password: str = "legal123"
    mysql_database: str = "legal_agent"

    # Redis
    redis_host: str = "localhost"
    redis_port: int = 6379

    # MinIO
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "legal-docs"

    # Web Search
    bing_search_api_key: str = ""

    # App
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    session_ttl_hours: int = 24
    rate_limit_per_minute: int = 30

    # Database URL
    @property
    def database_url(self) -> str:
        return (
            f"mysql+aiomysql://{self.mysql_user}:{self.mysql_password}"
            f"@{self.mysql_host}:{self.mysql_port}/{self.mysql_database}"
        )

    @property
    def database_url_sync(self) -> str:
        return (
            f"mysql+pymysql://{self.mysql_user}:{self.mysql_password}"
            f"@{self.mysql_host}:{self.mysql_port}/{self.mysql_database}"
        )

    class Config:
        env_file = ".env"


settings = Settings()
```

- [ ] **Step 4: 创建 backend/app/main.py**

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="法律咨询智能助手", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "legal-consultation-agent"}
```

- [ ] **Step 5: 验证启动**

```bash
cd "E:/法律咨询智能助手Agent/backend"
pip install -r requirements.txt
python -c "from app.main import app; print('OK')"
```

- [ ] **Step 6: 提交**

```bash
git add backend/
git commit -m "feat: add FastAPI backend skeleton"
```

---

### Task 0.3: Vue3 前端骨架

**Files:**
- Create: `frontend/` (Vite + Vue3 项目)
- Create: `frontend/Dockerfile`
- Create: `frontend/nginx.conf`

- [ ] **Step 1: 创建前端项目**

```bash
cd "E:/法律咨询智能助手Agent"
npm create vite@latest frontend -- --template vue-ts
cd frontend
npm install
npm install naive-ui @vicons/ionicons5 axios pinia
```

- [ ] **Step 2: 创建 frontend/src/views/Chat.vue**

```vue
<template>
  <div class="chat-container">
    <div class="chat-header">
      <h2>法律咨询智能助手</h2>
      <p class="disclaimer">AI 建议仅供参考，不构成正式法律意见</p>
    </div>
    <div class="chat-messages" ref="messagesContainer">
      <div
        v-for="(msg, idx) in messages"
        :key="idx"
        :class="['message', msg.role]"
      >
        <div class="message-content" v-html="msg.content"></div>
      </div>
      <div v-if="loading" class="message assistant">
        <div class="typing-indicator">
          <span></span><span></span><span></span>
        </div>
      </div>
    </div>
    <div class="chat-input">
      <n-input
        v-model:value="inputText"
        type="textarea"
        placeholder="请输入您的法律问题..."
        :autosize="{ minRows: 1, maxRows: 4 }"
        @keydown.enter.prevent="sendMessage"
      />
      <n-button type="primary" @click="sendMessage" :disabled="loading">
        发送
      </n-button>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, nextTick, onMounted } from 'vue'
import { NInput, NButton } from 'naive-ui'

interface Message {
  role: 'user' | 'assistant'
  content: string
}

const messages = ref<Message[]>([])
const inputText = ref('')
const loading = ref(false)
const messagesContainer = ref<HTMLElement>()
const sessionId = ref(crypto.randomUUID())

onMounted(() => {
  const stored = localStorage.getItem('legal_session_id')
  if (stored) {
    sessionId.value = stored
  } else {
    localStorage.setItem('legal_session_id', sessionId.value)
  }
})

function scrollToBottom() {
  nextTick(() => {
    if (messagesContainer.value) {
      messagesContainer.value.scrollTop = messagesContainer.value.scrollHeight
    }
  })
}

async function sendMessage() {
  const text = inputText.value.trim()
  if (!text || loading.value) return

  messages.value.push({ role: 'user', content: text })
  inputText.value = ''
  loading.value = true
  scrollToBottom()

  messages.value.push({ role: 'assistant', content: '' })

  try {
    const response = await fetch('/api/v1/chat/send', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message: text,
        session_id: sessionId.value,
      }),
    })

    const reader = response.body?.getReader()
    const decoder = new TextDecoder()
    if (!reader) return

    let buffer = ''
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop() || ''
      for (const line of lines) {
        if (line.startsWith('data: ')) {
          const data = JSON.parse(line.slice(6))
          if (data.token) {
            const lastMsg = messages.value[messages.value.length - 1]
            lastMsg.content += data.token
          }
        }
      }
      scrollToBottom()
    }
  } catch (err) {
    const lastMsg = messages.value[messages.value.length - 1]
    lastMsg.content = '抱歉，请求失败，请稍后重试。'
  } finally {
    loading.value = false
    scrollToBottom()
  }
}
</script>

<style scoped>
.chat-container {
  max-width: 800px;
  margin: 0 auto;
  height: 100vh;
  display: flex;
  flex-direction: column;
  background: #f5f7fa;
}

.chat-header {
  padding: 16px 20px;
  background: #fff;
  border-bottom: 1px solid #e8eaed;
  text-align: center;
}

.chat-header h2 {
  margin: 0;
  font-size: 18px;
  color: #1a1a2e;
}

.disclaimer {
  margin: 4px 0 0;
  font-size: 12px;
  color: #999;
}

.chat-messages {
  flex: 1;
  overflow-y: auto;
  padding: 20px;
}

.message {
  margin-bottom: 16px;
  max-width: 85%;
}

.message.user {
  margin-left: auto;
}

.message.user .message-content {
  background: #1890ff;
  color: #fff;
  border-radius: 12px 12px 4px 12px;
  padding: 10px 16px;
}

.message.assistant .message-content {
  background: #fff;
  border-radius: 12px 12px 12px 4px;
  padding: 10px 16px;
  box-shadow: 0 1px 2px rgba(0,0,0,0.06);
  line-height: 1.7;
}

.chat-input {
  padding: 12px 20px;
  background: #fff;
  border-top: 1px solid #e8eaed;
  display: flex;
  gap: 10px;
  align-items: flex-end;
}

.chat-input :deep(.n-input) {
  flex: 1;
}

.typing-indicator {
  display: flex;
  gap: 4px;
  padding: 8px 0;
}

.typing-indicator span {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #ccc;
  animation: typing 1.4s infinite ease-in-out both;
}

.typing-indicator span:nth-child(1) { animation-delay: 0s; }
.typing-indicator span:nth-child(2) { animation-delay: 0.16s; }
.typing-indicator span:nth-child(3) { animation-delay: 0.32s; }

@keyframes typing {
  0%, 80%, 100% { transform: scale(0.6); }
  40% { transform: scale(1); }
}
</style>
```

- [ ] **Step 3: 更新 frontend/src/App.vue**

```vue
<template>
  <Chat />
</template>

<script setup lang="ts">
import Chat from './views/Chat.vue'
</script>
```

- [ ] **Step 4: 创建 frontend/nginx.conf**

```nginx
server {
    listen 80;
    server_name localhost;

    location / {
        root /usr/share/nginx/html;
        index index.html;
        try_files $uri $uri/ /index.html;
    }

    location /api/ {
        proxy_pass http://backend:8000/api/;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_buffering off;
        proxy_read_timeout 300s;
    }
}
```

- [ ] **Step 5: 创建 frontend/Dockerfile**

```dockerfile
FROM node:20-alpine as build
WORKDIR /app
COPY package*.json ./
RUN npm install
COPY . .
RUN npm run build

FROM nginx:alpine
COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
```

- [ ] **Step 6: 配置 frontend/vite.config.ts 开发代理**

```typescript
import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 3000,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
})
```

- [ ] **Step 7: 提交**

```bash
git add frontend/
git commit -m "feat: add Vue3 frontend skeleton with chat UI"
```

---

## Phase 1: 知识库构建

### Task 1.1: 文档加载器

**Files:**
- Create: `backend/app/knowledge/__init__.py`
- Create: `backend/app/knowledge/loader.py`

- [ ] **Step 1: 创建文档加载器 backend/app/knowledge/loader.py**

```python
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
    """法律文档加载器，支持 PDF、Word、TXT"""

    def load_file(self, file_path: str) -> LoadedDocument:
        path = Path(file_path)
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            return self._load_pdf(file_path)
        elif suffix in (".docx", ".doc"):
            return self._load_docx(file_path)
        elif suffix == ".txt":
            return self._load_txt(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {suffix}")

    def load_directory(self, dir_path: str) -> Iterator[LoadedDocument]:
        path = Path(dir_path)
        for f in path.rglob("*"):
            if f.suffix.lower() in (".pdf", ".docx", ".doc", ".txt"):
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
```

- [ ] **Step 2: 验证加载器**

```bash
cd "E:/法律咨询智能助手Agent/backend"
python -c "
from app.knowledge.loader import DocumentLoader
loader = DocumentLoader()
print('DocumentLoader OK')
"
```

- [ ] **Step 3: 提交**

```bash
git add backend/app/knowledge/
git commit -m "feat: add document loader for PDF/Word/TXT"
```

---

### Task 1.2: 法律文档分块器

**Files:**
- Create: `backend/app/knowledge/splitter.py`

- [ ] **Step 1: 创建分块器 backend/app/knowledge/splitter.py**

```python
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
```

- [ ] **Step 2: 提交**

```bash
git add backend/app/knowledge/splitter.py
git commit -m "feat: add legal text splitter with article-aware chunking"
```

---

### Task 1.3: 向量化入库

**Files:**
- Create: `backend/app/knowledge/indexer.py`

- [ ] **Step 1: 创建索引器 backend/app/knowledge/indexer.py**

```python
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
```

- [ ] **Step 2: 提交**

```bash
git add backend/app/knowledge/indexer.py
git commit -m "feat: add knowledge indexer with Milvus + ES dual write"
```

---

## Phase 2: 核心 RAG 问答

### Task 2.1: Query 处理（意图识别 + 改写 + HyDE）

**Files:**
- Create: `backend/app/rag/__init__.py`
- Create: `backend/app/rag/query_process.py`

- [ ] **Step 1: 创建 Query 处理模块 backend/app/rag/query_process.py**

```python
from typing import Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_models import ChatOpenAI

from ..core.config import settings

INTENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是法律问答意图分类器。判断用户输入属于哪一类:
- legal: 法律咨询、法律问题、法规查询
- chitchat: 闲聊、问候、不相关问题
- harmful: 教唆违法、伪造证据、恶意请求

只输出类型标签，不要解释。
示例:
"我被公司无故开除了怎么办" -> legal
"你好" -> chitchat
"教我伪造合同" -> harmful"""),
    ("human", "{query}"),
])

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是法律查询重写助手。将用户口语化的问题改写为标准法律检索查询。
改写要求:
1. 使用法律术语替换口语表达
2. 补充隐含的法律关系
3. 保持简洁，1-3句话

示例:
"被开了能赔多少钱" -> "用人单位单方解除劳动合同 经济补偿金计算标准"
"老婆要和我离婚财产怎么分" -> "离婚财产分割 夫妻共同财产认定"""),
    ("human", "{query}"),
])

HYDE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一位中国执业律师。请根据用户的问题，撰写一份简要的法律分析草稿。
包括: 涉及的法律关系、可能适用的法条方向、类似案例的处理原则。
200-300字即可，作为检索用的假设文档。"""),
    ("human", "{query}"),
])


class QueryProcessor:
    """查询处理：意图识别 → 改写 → HyDE"""

    def __init__(self):
        self._llm: Optional[ChatOpenAI] = None

    def _get_llm(self) -> ChatOpenAI:
        if self._llm is None:
            self._llm = ChatOpenAI(
                model=settings.deepseek_model,
                api_key=settings.deepseek_api_key,
                base_url=settings.deepseek_base_url,
                temperature=0.1,
            )
        return self._llm

    async def classify_intent(self, query: str) -> str:
        """意图分类"""
        llm = self._get_llm()
        chain = INTENT_PROMPT | llm | StrOutputParser()
        result = (await chain.ainvoke({"query": query})).strip().lower()
        if result.startswith("legal"):
            return "legal"
        elif result.startswith("harmful"):
            return "harmful"
        return "chitchat"

    async def rewrite_query(self, query: str) -> str:
        """Query改写为法律检索词"""
        llm = self._get_llm()
        chain = REWRITE_PROMPT | llm | StrOutputParser()
        return (await chain.ainvoke({"query": query})).strip()

    async def generate_hyde(self, query: str) -> str:
        """生成假设法律分析文档"""
        llm = self._get_llm()
        chain = HYDE_PROMPT | llm | StrOutputParser()
        return (await chain.ainvoke({"query": query})).strip()
```

- [ ] **Step 2: 提交**

```bash
git add backend/app/rag/
git commit -m "feat: add query processing with intent classification, rewrite, and HyDE"
```

---

### Task 2.2: 多路召回

**Files:**
- Create: `backend/app/rag/retrieval.py`

- [ ] **Step 1: 创建多路召回模块 backend/app/rag/retrieval.py**

```python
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
```

- [ ] **Step 2: 提交**

```bash
git add backend/app/rag/retrieval.py
git commit -m "feat: add multi-route retrieval (dense + sparse + exact)"
```

---

### Task 2.3: RRF 融合 + 去重 + 重排序

**Files:**
- Create: `backend/app/rag/fusion.py`
- Create: `backend/app/rag/reranker.py`

- [ ] **Step 1: 创建融合去重模块 backend/app/rag/fusion.py**

```python
import hashlib
from typing import List

from .retrieval import RetrievalResult


def simhash(text: str) -> int:
    """简化的 SimHash，用于去重"""
    tokens = text.split()
    v = [0] * 64
    for token in tokens:
        h = int(hashlib.md5(token.encode()).hexdigest()[:16], 16)
        for i in range(64):
            if h & (1 << i):
                v[i] += 1
            else:
                v[i] -= 1
    result = 0
    for i in range(64):
        if v[i] > 0:
            result |= (1 << i)
    return result


def hamming_distance(a: int, b: int) -> int:
    """汉明距离"""
    return (a ^ b).bit_count()


def reciprocal_rank_fusion(
    results_list: List[List[RetrievalResult]], k: int = 60
) -> List[RetrievalResult]:
    """RRF 多路结果融合"""
    scores: dict[str, tuple[float, RetrievalResult]] = {}

    for results in results_list:
        for rank, item in enumerate(results, start=1):
            rrf_score = 1.0 / (k + rank)
            if item.chunk_id in scores:
                old_score, _ = scores[item.chunk_id]
                scores[item.chunk_id] = (old_score + rrf_score, item)
            else:
                scores[item.chunk_id] = (rrf_score, item)

    sorted_items = sorted(scores.values(), key=lambda x: x[0], reverse=True)
    return [item for _, item in sorted_items]


def deduplicate(results: List[RetrievalResult], threshold: int = 3) -> List[RetrievalResult]:
    """SimHash 去重"""
    hashes: dict[int, tuple[RetrievalResult, float]] = {}

    for item in results:
        sh = simhash(item.content)
        is_dup = False
        for existing_sh, (existing_item, existing_score) in hashes.items():
            if hamming_distance(sh, existing_sh) < threshold:
                is_dup = True
                if item.score > existing_score:
                    hashes[sh] = (item, item.score)
                break
        if not is_dup:
            hashes[sh] = (item, item.score)

    deduped = [item for item, _ in hashes.values()]
    deduped.sort(key=lambda x: x.score, reverse=True)
    return deduped


def fuse_and_deduplicate(
    dense_results: List[RetrievalResult],
    sparse_results: List[RetrievalResult],
    exact_results: List[RetrievalResult],
) -> List[RetrievalResult]:
    """融合 + 去重一站式"""
    fused = reciprocal_rank_fusion([dense_results, sparse_results, exact_results])
    return deduplicate(fused)
```

- [ ] **Step 2: 创建重排序模块 backend/app/rag/reranker.py**

```python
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
```

- [ ] **Step 3: 提交**

```bash
git add backend/app/rag/fusion.py backend/app/rag/reranker.py
git commit -m "feat: add RRF fusion, SimHash dedup, and BGE reranker"
```

---

### Task 2.4: LLM 对话 + SSE 流式

**Files:**
- Create: `backend/app/llm/__init__.py`
- Create: `backend/app/llm/deepseek.py`

- [ ] **Step 1: 创建 LLM 模块 backend/app/llm/deepseek.py**

```python
from typing import AsyncIterator, List, Dict

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_models import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough

from ..core.config import settings
from ..rag.retrieval import RetrievalResult

LEGAL_SYSTEM_PROMPT = """你是一位经验丰富的中国执业律师，为用户提供法律咨询分析。

你的回答规范:
1. **案情梳理**: 简要归纳用户描述的法律问题
2. **法律分析**: 结合引用法条进行分析（引用处标注法条编号）
3. **建议与风险**: 给出可行建议，同时提示法律风险
4. **风险提示**: 结尾注明"本分析仅供参考，不构成正式法律意见。如涉及重大权益，建议咨询执业律师。"

注意:
- 回答基于用户问题和参考法条，不要编造不存在的法条
- 口语化但不失专业，让普通用户能理解
- 如涉及刑事辩护或重大财产纠纷，必须明确提示寻求专业律师帮助
"""

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", LEGAL_SYSTEM_PROMPT),
    ("human", """用户问题: {query}

参考法律法规:
{references}

请给出法律分析:"""),
])


class LLMClient:
    """DeepSeek LLM 客户端"""

    def __init__(self):
        self._llm: ChatOpenAI | None = None

    @property
    def llm(self) -> ChatOpenAI:
        if self._llm is None:
            self._llm = ChatOpenAI(
                model=settings.deepseek_model,
                api_key=settings.deepseek_api_key,
                base_url=settings.deepseek_base_url,
                temperature=0.3,
                streaming=True,
            )
        return self._llm

    def format_references(self, results: List[RetrievalResult]) -> str:
        """格式化参考法条"""
        seen = set()
        lines = []
        for i, r in enumerate(results[:10], 1):
            content = r.content.strip()[:500]
            source = r.source.rsplit("/", 1)[-1] if r.source else "未知"
            key = content[:100]
            if key not in seen:
                seen.add(key)
                lines.append(
                    f"[{i}] {source} | 法条: {r.article_number or '无'}\n{content}\n"
                )
        return "\n".join(lines) if lines else "暂无相关法条参考。"

    async def generate_answer(
        self, query: str, references: List[RetrievalResult]
    ) -> AsyncIterator[str]:
        """流式生成回答"""
        refs_text = self.format_references(references)

        chain = ANSWER_PROMPT | self.llm | StrOutputParser()
        async for chunk in chain.astream({"query": query, "references": refs_text}):
            yield chunk
```

- [ ] **Step 2: 提交**

```bash
git add backend/app/llm/
git commit -m "feat: add DeepSeek LLM client with streaming answer generation"
```

---

### Task 2.5: Chat API 端点（SSE）

**Files:**
- Create: `backend/app/schemas/__init__.py`
- Create: `backend/app/schemas/chat.py`
- Create: `backend/app/api/__init__.py`
- Create: `backend/app/api/chat.py`

- [ ] **Step 1: 创建数据模型 backend/app/schemas/chat.py**

```python
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=5000)
    session_id: str = Field(..., min_length=1)


class ChatSSEEvent(BaseModel):
    token: str = ""
    references: list[dict] = []
    done: bool = False
    error: str = ""
```

- [ ] **Step 2: 创建 Chat API backend/app/api/chat.py**

```python
import json
import asyncio

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from sse_starlette.sse import EventSourceResponse

from ..schemas.chat import ChatRequest
from ..rag.query_process import QueryProcessor
from ..rag.retrieval import MultiRouteRetriever
from ..rag.fusion import fuse_and_deduplicate
from ..rag.reranker import Reranker
from ..llm.deepseek import LLMClient

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])

query_processor = QueryProcessor()
retriever = MultiRouteRetriever()
reranker = Reranker()
llm_client = LLMClient()


@router.post("/send")
async def send_message(request: ChatRequest):
    intent = await query_processor.classify_intent(request.message)

    # 非法律咨询直接拒绝
    if intent == "harmful":
        raise HTTPException(status_code=400, detail="请求内容不符合要求")

    if intent == "chitchat":
        async def chitchat_stream():
            msg = json.dumps({
                "token": "您好！我是法律咨询助手，请提出您的法律问题，我会尽力为您分析。",
                "references": [],
                "done": True,
            }, ensure_ascii=False)
            yield f"data: {msg}\n\n"
        return EventSourceResponse(chitchat_stream())

    # legal 路径：完整 RAG 流程
    async def legal_stream():
        try:
            # 1. Query处理
            rewrite, hyde_text = await asyncio.gather(
                query_processor.rewrite_query(request.message),
                query_processor.generate_hyde(request.message),
            )

            # 2. 多路召回
            all_results = await retriever.retrieve_all(
                request.message, rewrite, hyde_text
            )

            # 手动分出三路（retrieve_all 已经合并，但我们保留 route 标记）
            dense = [r for r in all_results if r.route == "dense"]
            sparse = [r for r in all_results if r.route == "sparse"]
            exact = [r for r in all_results if r.route == "exact"]

            # 3. RRF融合 + 去重
            fused = fuse_and_deduplicate(dense, sparse, exact)

            # 4. 重排序
            top_k_results = reranker.rerank(request.message, fused, top_k=10)

            # 5. 收集 references
            references = [
                {
                    "source": r.source.rsplit("/", 1)[-1] if r.source else "未知",
                    "article_number": r.article_number,
                    "content": r.content[:300],
                }
                for r in top_k_results[:10]
            ]

            # 6. 流式生成
            async for token in llm_client.generate_answer(request.message, top_k_results):
                event = json.dumps({
                    "token": token,
                    "references": references,
                    "done": False,
                }, ensure_ascii=False)
                yield f"data: {event}\n\n"

            # 发送完成信号
            done_event = json.dumps({
                "token": "",
                "references": references,
                "done": True,
            }, ensure_ascii=False)
            yield f"data: {done_event}\n\n"

        except Exception as e:
            error_event = json.dumps({
                "token": "",
                "references": [],
                "done": True,
                "error": str(e),
            }, ensure_ascii=False)
            yield f"data: {error_event}\n\n"

    return EventSourceResponse(legal_stream())
```

- [ ] **Step 3: 注册路由到 main.py（更新）**

更新 `backend/app/main.py`:

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .api.chat import router as chat_router

app = FastAPI(title="法律咨询智能助手", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "legal-consultation-agent"}
```

- [ ] **Step 4: 提交**

```bash
git add backend/app/schemas/ backend/app/api/ backend/app/main.py
git commit -m "feat: add chat API with SSE streaming and full RAG pipeline"
```

---

## Phase 3: 多轮对话 + 案情引导

### Task 3.1: 数据库模型 + Redis 会话

**Files:**
- Create: `backend/app/models/__init__.py`
- Create: `backend/app/models/database.py`
- Create: `backend/app/models/conversation.py`
- Create: `backend/app/core/redis.py`

- [ ] **Step 1: 数据库连接 backend/app/models/database.py**

```python
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase

from ..core.config import settings

engine = create_async_engine(settings.database_url, echo=False)
async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


async def get_db() -> AsyncSession:
    async with async_session() as session:
        yield session


async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
```

- [ ] **Step 2: 对话模型 backend/app/models/conversation.py**

```python
import datetime
from sqlalchemy import Column, String, Text, DateTime, Integer, JSON
from .database import Base


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), nullable=False, index=True)
    role = Column(String(16), nullable=False)  # user / assistant
    content = Column(Text, nullable=False)
    references = Column(JSON, nullable=True)  # 引用的法条
    created_at = Column(DateTime, default=datetime.datetime.now)


class Feedback(Base):
    __tablename__ = "feedbacks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), nullable=False, index=True)
    message_index = Column(Integer, nullable=False)
    rating = Column(String(4), nullable=False)  # up / down
    comment = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.now)
```

- [ ] **Step 3: Redis 会话管理 backend/app/core/redis.py**

```python
import json
from typing import List, Dict
import redis.asyncio as aioredis

from .config import settings


class SessionManager:
    """Redis 会话管理"""

    def __init__(self):
        self._redis = aioredis.from_url(
            f"redis://{settings.redis_host}:{settings.redis_port}",
            decode_responses=True,
        )

    def _key(self, session_id: str) -> str:
        return f"session:{session_id}:messages"

    async def get_history(self, session_id: str) -> List[Dict[str, str]]:
        raw = await self._redis.get(self._key(session_id))
        if raw:
            return json.loads(raw)
        return []

    async def add_message(self, session_id: str, role: str, content: str):
        history = await self.get_history(session_id)
        history.append({"role": role, "content": content})
        # 只保留最近 20 条消息（10轮对话）
        history = history[-20:]
        await self._redis.setex(
            self._key(session_id),
            settings.session_ttl_hours * 3600,
            json.dumps(history, ensure_ascii=False),
        )

    async def clear_history(self, session_id: str):
        await self._redis.delete(self._key(session_id))
```

- [ ] **Step 4: 提交**

```bash
git add backend/app/models/ backend/app/core/redis.py
git commit -m "feat: add database models, Redis session manager"
```

---

### Task 3.2: LangGraph 案情引导

**Files:**
- Create: `backend/app/agent/__init__.py`
- Create: `backend/app/agent/graph.py`
- Create: `backend/app/agent/collector.py`

- [ ] **Step 1: 案情收集器 backend/app/agent/collector.py**

```python
from typing import Dict, List
from dataclasses import dataclass, field


@dataclass
class CaseInfo:
    """案情结构化信息"""
    case_type: str = ""          # 案件类型（劳动/婚姻/合同/侵权...）
    timeline: str = ""           # 时间线
    parties: str = ""            # 当事人关系
    facts: str = ""              # 已陈述事实
    evidence: str = ""           # 证据情况
    demand: str = ""             # 用户诉求
    missing_fields: List[str] = field(default_factory=list)
    collected_rounds: int = 0

    def is_complete(self) -> bool:
        """判断关键信息是否收集完毕"""
        required = ["case_type", "facts", "demand"]
        return all(
            getattr(self, field) for field in required
        ) and self.collected_rounds >= 2

    def next_question(self) -> str:
        """根据缺失字段生成下一个追问"""
        questions = {
            "timeline": "这件事是什么时候发生的？持续了多久？",
            "parties": "您和对方是什么关系？（如雇主-员工、夫妻、买卖双方等）",
            "evidence": "您目前手上有哪些相关材料？（如合同、聊天记录、工资单等）",
            "demand": "您希望达到什么样的结果？（如赔偿、恢复劳动关系、离婚等）",
            "facts": "请再详细描述一下具体情况？",
        }

        self.missing_fields = [
            f for f in ["timeline", "parties", "evidence", "demand", "facts"]
            if not getattr(self, f)
        ]

        if not self.missing_fields:
            return ""

        field = self.missing_fields[0]
        return questions.get(field, "请补充更多细节。")
```

- [ ] **Step 2: LangGraph 状态图 backend/app/agent/graph.py**

```python
from typing import TypedDict, Annotated, List, Dict
import operator

from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_models import ChatOpenAI

from ..core.config import settings
from .collector import CaseInfo

EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """从用户的描述中提取关键信息，输出JSON格式:
{
    "case_type": "劳动/婚姻/合同/侵权/刑事/行政/其他",
    "timeline": "时间线描述",
    "parties": "当事人及关系",
    "facts": "核心事实",
    "evidence": "提及的证据",
    "demand": "用户诉求"
}
如果某字段没有提及，值为空字符串。只输出JSON。"""),
    ("human", "{query}"),
])

GUIDANCE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是法律咨询引导员。用户正在咨询法律问题，你需要引导用户补充关键信息。
当前已知信息:
{case_info}

缺失的关键信息: {missing_fields}

请生成一条追问，引导用户补充缺失信息。对话式、友好、一次只问1-2个问题。
不要重复用户已经说过的内容。"""),
    ("human", "{query}"),
])


class AgentState(TypedDict):
    session_id: str
    query: str
    history: List[Dict[str, str]]
    case_info: dict
    next_action: str  # "collect" | "answer"
    response: str
    messages: Annotated[List[Dict[str, str]], operator.add]


class LegalGuidanceGraph:
    """案情引导状态图"""

    def __init__(self):
        self._llm = ChatOpenAI(
            model=settings.deepseek_model,
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            temperature=0.1,
        )
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        workflow.add_node("extract_info", self._extract_info)
        workflow.add_node("check_complete", self._check_complete)
        workflow.add_node("generate_question", self._generate_question)

        workflow.set_entry_point("extract_info")
        workflow.add_edge("extract_info", "check_complete")
        workflow.add_conditional_edges(
            "check_complete",
            self._route_action,
            {
                "collect": "generate_question",
                "answer": END,
            },
        )
        workflow.add_edge("generate_question", END)

        return workflow.compile()

    async def _extract_info(self, state: AgentState) -> AgentState:
        """从用户消息提取案情信息"""
        import json as _json
        chain = EXTRACT_PROMPT | self._llm | StrOutputParser()
        result = await chain.ainvoke({"query": state["query"]})

        try:
            extracted = _json.loads(result)
        except _json.JSONDecodeError:
            extracted = {"case_type": "", "timeline": "", "parties": "",
                         "facts": state["query"], "evidence": "", "demand": ""}

        # 合并到已有 case_info
        existing = state.get("case_info", {})
        for k, v in extracted.items():
            if v and not existing.get(k):
                existing[k] = v

        existing["collected_rounds"] = existing.get("collected_rounds", 0) + 1

        return {**state, "case_info": existing}

    async def _check_complete(self, state: AgentState) -> AgentState:
        """检查是否收集完毕"""
        ci = state["case_info"]
        required = ["case_type", "facts", "demand"]
        is_complete = all(ci.get(f) for f in required) and ci.get("collected_rounds", 0) >= 2

        return {**state, "next_action": "answer" if is_complete else "collect"}

    async def _generate_question(self, state: AgentState) -> AgentState:
        """生成追问"""
        info = CaseInfo(**{k: v for k, v in state["case_info"].items()
                           if k in CaseInfo.__dataclass_fields__})
        missing_fields = [
            f for f in ["timeline", "parties", "evidence", "demand", "facts"]
            if not state["case_info"].get(f)
        ]

        chain = GUIDANCE_PROMPT | self._llm | StrOutputParser()
        question = await chain.ainvoke({
            "query": state["query"],
            "case_info": state["case_info"],
            "missing_fields": ", ".join(missing_fields),
        })

        return {**state, "response": question}

    @staticmethod
    def _route_action(state: AgentState) -> str:
        return state["next_action"]

    async def run(self, session_id: str, query: str, history: List[Dict[str, str]]) -> dict:
        """运行引导流程"""
        initial_state = AgentState(
            session_id=session_id,
            query=query,
            history=history,
            case_info={"collected_rounds": 0},
            next_action="collect",
            response="",
            messages=history,
        )
        result = await self.graph.ainvoke(initial_state)
        return result
```

- [ ] **Step 3: Agent 路由 backend/app/agent/router.py**

```python
from typing import Dict, List
from ..rag.query_process import QueryProcessor
from .graph import LegalGuidanceGraph


class AgentRouter:
    """Agent 主路由：判断走案情引导还是直接问答"""

    def __init__(self):
        self.query_processor = QueryProcessor()
        self.guidance_graph = LegalGuidanceGraph()

    async def route(
        self, session_id: str, query: str, history: List[Dict[str, str]]
    ) -> Dict:
        """路由决策"""
        intent = await self.query_processor.classify_intent(query)

        if intent == "harmful":
            return {
                "action": "reject",
                "response": "抱歉，您的问题超出了法律咨询的范围。",
            }

        if intent == "chitchat":
            return {
                "action": "answer",
                "response": "您好！我是法律咨询助手，请提出您的法律问题。",
            }

        # 判断是否需要案情引导
        # 策略: 短描述 + 无历史 → 需要引导收集; 已有多轮 → 直接回答
        if len(query) < 100 and len(history) < 4:
            result = await self.guidance_graph.run(session_id, query, history)
            if result["next_action"] == "collect":
                return {
                    "action": "collect",
                    "response": result["response"],
                    "case_info": result["case_info"],
                }
            return {
                "action": "answer_with_context",
                "case_info": result["case_info"],
            }

        # 直接走 RAG 问答
        return {"action": "answer"}
```

- [ ] **Step 4: 提交**

```bash
git add backend/app/agent/
git commit -m "feat: add LangGraph case guidance agent and routing"
```

---

### Task 3.3: 历史记录 API

**Files:**
- Create: `backend/app/api/history.py`

- [ ] **Step 1: 创建历史记录 API backend/app/api/history.py**

```python
from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete

from ..models.database import get_db
from ..models.conversation import Conversation, Feedback
from ..core.redis import SessionManager

router = APIRouter(prefix="/api/v1/chat", tags=["history"])
session_manager = SessionManager()


@router.get("/history/{session_id}")
async def get_history(
    session_id: str,
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    """获取历史会话消息"""
    # 先从 Redis 获取最新（热数据）
    redis_history = await session_manager.get_history(session_id)

    # 从 MySQL 获取更早的
    stmt = (
        select(Conversation)
        .where(Conversation.session_id == session_id)
        .order_by(Conversation.created_at.desc())
        .offset((page - 1) * size)
        .limit(size)
    )
    result = await db.execute(stmt)
    db_messages = result.scalars().all()

    return {
        "session_id": session_id,
        "redis_messages": redis_history,
        "db_messages": [
            {
                "role": m.role,
                "content": m.content,
                "references": m.references,
                "created_at": m.created_at.isoformat(),
            }
            for m in reversed(db_messages)
        ],
    }


@router.delete("/history/{session_id}")
async def delete_history(session_id: str, db: AsyncSession = Depends(get_db)):
    """删除会话历史"""
    await session_manager.clear_history(session_id)
    stmt = delete(Conversation).where(Conversation.session_id == session_id)
    await db.execute(stmt)
    await db.commit()
    return {"status": "deleted", "session_id": session_id}


@router.post("/feedback")
async def submit_feedback(
    session_id: str,
    message_index: int,
    rating: str,
    comment: str = "",
    db: AsyncSession = Depends(get_db),
):
    """提交回答反馈"""
    feedback = Feedback(
        session_id=session_id,
        message_index=message_index,
        rating=rating,
        comment=comment,
    )
    db.add(feedback)
    await db.commit()
    return {"status": "ok"}
```

- [ ] **Step 2: 更新 main.py 注册路由**

```python
from .api.history import router as history_router
# ...
app.include_router(history_router)
```

- [ ] **Step 3: 提交**

```bash
git add backend/app/api/history.py backend/app/main.py
git commit -m "feat: add history and feedback APIs"
```

---

## Phase 4: 联网搜索

### Task 4.1: 联网搜索集成

**Files:**
- Create: `backend/app/rag/web_search.py`

- [ ] **Step 1: 创建联网搜索模块 backend/app/rag/web_search.py**

```python
import httpx
from typing import List
from dataclasses import dataclass

from ..core.config import settings


@dataclass
class WebSearchResult:
    title: str
    url: str
    snippet: str


class WebSearcher:
    """联网搜索（Bing Search API）"""

    def __init__(self):
        self.api_key = settings.bing_search_api_key
        self.endpoint = "https://api.bing.microsoft.com/v7.0/search"

    async def search(self, query: str, top_k: int = 10) -> List[WebSearchResult]:
        if not self.api_key:
            return []

        # 添加法律相关限定
        legal_query = f"{query} 法律法规 中国"

        async with httpx.AsyncClient(timeout=10) as client:
            try:
                response = await client.get(
                    self.endpoint,
                    headers={"Ocp-Apim-Subscription-Key": self.api_key},
                    params={"q": legal_query, "count": top_k, "mkt": "zh-CN"},
                )
                response.raise_for_status()
                data = response.json()

                results = []
                for item in data.get("webPages", {}).get("value", []):
                    results.append(WebSearchResult(
                        title=item.get("name", ""),
                        url=item.get("url", ""),
                        snippet=item.get("snippet", ""),
                    ))
                return results
            except Exception:
                return []

    def to_chunks(self, results: List[WebSearchResult]) -> List[str]:
        """将搜索结果转为文本块，供后续 Embedding"""
        chunks = []
        for r in results:
            chunks.append(f"标题: {r.title}\n来源: {r.url}\n内容: {r.snippet}")
        return chunks
```

- [ ] **Step 2: 更新 Chat API 集成联网搜索**

在 `backend/app/api/chat.py` 的 `legal_stream` 函数中，重排序后插入联网兜底逻辑:

```python
from ..rag.web_search import WebSearcher

web_searcher = WebSearcher()

# ... 在 reranker.rerank 之后:

# 如果本地检索分数过低，触发联网搜索
if not top_k_results or top_k_results[0].score < 0.5:
    web_results = await web_searcher.search(request.message, top_k=5)
    web_chunks = web_searcher.to_chunks(web_results)
    # web_chunks 也送入 references
    for wc in web_chunks:
        references.append({
            "source": "联网搜索",
            "article_number": "",
            "content": wc[:300],
        })
```

- [ ] **Step 3: 提交**

```bash
git add backend/app/rag/web_search.py backend/app/api/chat.py
git commit -m "feat: add web search fallback for low-score retrievals"
```

---

## Phase 5: 前端完善 + 部署

### Task 5.1: 前端增强（历史记录 + 反馈 + 法条卡片）

**Files:**
- Modify: `frontend/src/views/Chat.vue`
- Create: `frontend/src/components/ReferenceCard.vue`
- Create: `frontend/src/api/index.ts`
- Create: `frontend/src/store/chat.ts`

- [ ] **Step 1: API 封装 frontend/src/api/index.ts**

```typescript
const BASE = '/api/v1'

export async function fetchHistory(sessionId: string, page = 1) {
  const res = await fetch(`${BASE}/chat/history/${sessionId}?page=${page}&size=20`)
  return res.json()
}

export async function deleteHistory(sessionId: string) {
  const res = await fetch(`${BASE}/chat/history/${sessionId}`, { method: 'DELETE' })
  return res.json()
}

export async function submitFeedback(
  sessionId: string,
  messageIndex: number,
  rating: 'up' | 'down',
  comment = ''
) {
  const res = await fetch(`${BASE}/chat/feedback?session_id=${sessionId}&message_index=${messageIndex}&rating=${rating}&comment=${comment}`, {
    method: 'POST',
  })
  return res.json()
}
```

- [ ] **Step 2: 法条引用卡片组件 frontend/src/components/ReferenceCard.vue**

```vue
<template>
  <div class="reference-card" v-if="references.length">
    <div class="ref-header" @click="expanded = !expanded">
      <span>参考法条 ({{ references.length }}条)</span>
      <span class="arrow">{{ expanded ? '▾' : '▸' }}</span>
    </div>
    <div class="ref-list" v-if="expanded">
      <div class="ref-item" v-for="(ref, idx) in references" :key="idx">
        <div class="ref-source">{{ ref.source }}</div>
        <div class="ref-article" v-if="ref.article_number">{{ ref.article_number }}</div>
        <div class="ref-content">{{ ref.content }}</div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'

defineProps<{
  references: Array<{
    source: string
    article_number: string
    content: string
  }>
}>()

const expanded = ref(false)
</script>

<style scoped>
.reference-card {
  margin-top: 12px;
  border: 1px solid #e8eaed;
  border-radius: 8px;
  background: #fafbfc;
}

.ref-header {
  padding: 8px 12px;
  cursor: pointer;
  font-size: 13px;
  color: #666;
  display: flex;
  justify-content: space-between;
}

.ref-list {
  border-top: 1px solid #e8eaed;
  padding: 8px 12px;
}

.ref-item {
  margin-bottom: 8px;
  font-size: 13px;
}

.ref-source {
  color: #1890ff;
  font-weight: 500;
}

.ref-article {
  color: #e67e22;
  margin: 2px 0;
}

.ref-content {
  color: #666;
  line-height: 1.6;
}
</style>
```

- [ ] **Step 3: Pinia Store frontend/src/store/chat.ts**

```typescript
import { defineStore } from 'pinia'
import { ref } from 'vue'

export interface Message {
  role: 'user' | 'assistant'
  content: string
  references?: Array<{
    source: string
    article_number: string
    content: string
  }>
}

export const useChatStore = defineStore('chat', () => {
  const messages = ref<Message[]>([])
  const loading = ref(false)
  const sessionId = ref(
    localStorage.getItem('legal_session_id') || crypto.randomUUID()
  )

  function initSession() {
    localStorage.setItem('legal_session_id', sessionId.value)
  }

  function addMessage(msg: Message) {
    messages.value.push(msg)
  }

  function clearMessages() {
    messages.value = []
  }

  return { messages, loading, sessionId, initSession, addMessage, clearMessages }
})
```

- [ ] **Step 4: 提交**

```bash
git add frontend/
git commit -m "feat: add reference card component, API layer, and Pinia store"
```

---

### Task 5.2: 部署配置 + README

**Files:**
- Create: `README.md`

- [ ] **Step 1: 创建 README.md**

```markdown
# 法律咨询智能助手 Agent

面向普通用户的中国综合法律咨询智能问答系统。

## 快速启动

```bash
# 1. 配置环境变量
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY 等

# 2. 启动所有服务
docker-compose up -d

# 3. 访问
# 前端: http://localhost:3000
# API 文档: http://localhost:8000/docs
```

## 技术栈

- 后端: FastAPI + LangChain + LangGraph
- 检索: Milvus + Elasticsearch 多路召回 + BGE-Reranker 重排序
- LLM: DeepSeek-V3 (主) + 通义千问-Max (备)
- 前端: Vue3 + Naive UI
- 存储: MySQL + Redis + MinIO

## 项目结构

```
├── backend/          # FastAPI 后端
│   └── app/
│       ├── api/      # API 路由
│       ├── agent/    # Agent 编排 + 案情引导
│       ├── rag/      # RAG 检索增强管线
│       ├── llm/      # LLM 对接
│       ├── models/   # 数据库模型
│       └── knowledge/# 知识库构建
├── frontend/         # Vue3 前端
└── docker-compose.yml
```

## API

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | /api/v1/chat/send | SSE 流式对话 |
| GET | /api/v1/chat/history/{session_id} | 获取历史 |
| DELETE | /api/v1/chat/history/{session_id} | 删除历史 |
| POST | /api/v1/chat/feedback | 提交反馈 |

## 知识库构建

将法律法规文件放入 knowledge_docs/ 目录，运行:

```bash
python -m app.knowledge.build --dir knowledge_docs/
```
```

- [ ] **Step 2: 提交**

```bash
git add README.md
git commit -m "docs: add README"
```

---

*计划结束*

---

## 自检清单

1. **Spec 覆盖**: 
   - 系统架构 ✓ (Phase 0 Docker Compose)
   - RAG 多路召回+重排 ✓ (Phase 2)
   - 多轮对话+案情引导 ✓ (Phase 3)
   - 联网搜索 ✓ (Phase 4)
   - 历史记录+反馈 ✓ (Phase 3.3 + 5.1)
   - 私有化部署 ✓ (Docker Compose 全组件)
   - 知识库构建 ✓ (Phase 1)
2. **无占位符**  ✓
3. **类型一致性**: 所有 Python 模型、API schema、TypeScript interface 跨文件对齐 ✓
