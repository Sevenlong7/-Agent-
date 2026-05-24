# 法律咨询智能助手 Agent

面向普通用户的 AI 法律咨询智能问答系统。基于 RAG（检索增强生成）技术，从中国法律知识库中检索相关法条，结合 DeepSeek 大模型生成专业、结构化的法律分析建议。

## 功能特性

- **智能问答**：口语化法律问题 → 专业法律分析建议
- **RAG 管线**：意图分类 → Query Rewrite + HyDE → 多路召回（Dense + Sparse + Exact）→ RRF 融合 → BGE-Reranker 精排 → 流式生成
- **上下文记忆**：多轮对话支持，Redis 会话管理
- **案情引导**：信息不足时主动追问，收集关键要素
- **联网搜索**：本地检索不足时自动 Bing 搜索兜底
- **流式输出**：SSE 实时推送，阶段状态可视化

## 系统架构

```
用户浏览器 (Vue 3) ──SSE──► FastAPI 后端
                              │
    ┌─────────────────────────┼─────────────────────────┐
    │                         │                         │
    ▼                         ▼                         ▼
DeepSeek API           Milvus + ES               MySQL + Redis
(LLM 推理)            (向量/全文检索)            (持久化/缓存)
```

## 快速开始

### 前置要求

- Docker & Docker Compose
- DeepSeek API Key（[申请地址](https://platform.deepseek.com/)）
- Python 3.12+（仅本地开发需要）

### 方式一：一键初始化

**Windows PowerShell:**
```powershell
.\setup.ps1
```

**macOS / Linux:**
```bash
chmod +x setup.sh
./setup.sh
```

### 方式二：手动部署

```bash
# 1. 配置环境变量
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY=sk-xxx

# 2. 启动所有服务
docker-compose up -d

# 3. 构建知识库（首次）
docker-compose run --rm backend python -m app.knowledge.build --dir knowledge_docs/

# 4. 访问
# 前端: http://localhost:3000
# API 文档: http://localhost:8000/docs
# 健康检查: http://localhost:8000/health
```

### 本地开发

```bash
# 后端
cd backend
pip install -r requirements.txt
# 修改 .env 中所有 HOST 为 localhost
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 前端
cd frontend
npm install
npm run dev
```

## 项目结构

```
├── backend/                  # FastAPI 后端
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app/
│       ├── main.py           # 应用入口
│       ├── api/
│       │   ├── chat.py       # 核心对话接口 (SSE)
│       │   └── history.py    # 历史记录 + 反馈
│       ├── rag/              # RAG 检索增强管线
│       │   ├── query_process.py  # 意图分类 / Rewrite / HyDE
│       │   ├── retrieval.py      # 多路并行召回
│       │   ├── fusion.py         # RRF 融合 + SimHash 去重
│       │   ├── reranker.py       # BGE-Reranker 精排
│       │   └── web_search.py     # Bing 联网搜索
│       ├── llm/
│       │   └── deepseek.py   # DeepSeek LLM 客户端
│       ├── agent/            # LangGraph 案情引导
│       │   ├── collector.py  # 案情信息结构
│       │   ├── graph.py      # 引导状态图
│       │   └── router.py     # 路由决策
│       ├── knowledge/        # 知识库构建
│       │   ├── build.py      # CLI 入口
│       │   ├── loader.py     # 文档加载 (PDF/Word/TXT)
│       │   ├── splitter.py   # 法律文档分块
│       │   └── indexer.py    # 向量化 + 双写入库
│       ├── core/
│       │   ├── config.py     # 全局配置
│       │   └── redis.py      # Redis 会话管理
│       ├── models/           # SQLAlchemy 数据模型
│       └── schemas/          # Pydantic 请求/响应模型
├── frontend/                 # Vue 3 前端
│   ├── Dockerfile
│   ├── nginx.conf
│   └── src/
│       ├── App.vue
│       ├── views/Chat.vue    # 核心对话页面
│       ├── api/index.ts      # API 调用
│       └── store/chat.ts     # Pinia 状态管理
├── knowledge_docs/           # 法律文档（知识库素材）
├── docs/superpowers/         # 设计文档
├── docker-compose.yml        # Docker 编排
├── .env.example              # 环境变量模板
├── setup.sh                  # Linux/Mac 初始化脚本
├── setup.ps1                 # Windows 初始化脚本
└── README.md
```

## 技术栈

| 层级 | 技术 |
|------|------|
| Web 框架 | FastAPI (Python 3.12) + uvicorn |
| 前端 | Vue 3 + TypeScript + Vite + Naive UI |
| LLM 编排 | LangChain 0.3 + LangGraph 0.2 |
| LLM | DeepSeek-Chat API |
| Embedding | BGE-M3 (1024维, SentenceTransformer) |
| 精排 | BGE-Reranker-v2-m3 (FlagEmbedding) |
| 向量数据库 | Milvus 2.4 |
| 搜索引擎 | Elasticsearch 8.11 |
| 缓存 | Redis 7 |
| 数据库 | MySQL 8.0 + SQLAlchemy (async) |
| 对象存储 | MinIO |
| 容器化 | Docker Compose (8 服务) |

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/health` | 健康检查 |
| `POST` | `/api/v1/chat/send` | SSE 流式对话 |
| `GET` | `/api/v1/chat/history/{session_id}` | 获取会话历史 |
| `DELETE` | `/api/v1/chat/history/{session_id}` | 删除会话历史 |
| `POST` | `/api/v1/chat/feedback` | 提交回答反馈 |

### SSE 事件格式

```json
// 状态进度
{"status": "analyzing"}
// Token 流
{"token": "您", "references": [...], "done": false}
// 完成
{"token": "", "references": [...], "done": true}
```

状态映射：`analyzing` → `retrieving` → `reranking` → `generating`

## Docker 服务说明

| 服务 | 端口 | 说明 |
|------|------|------|
| backend | 8000 | FastAPI 后端 |
| frontend | 3000:80 | Nginx + Vue 前端 |
| mysql | 3307:3306 | 对话持久化 |
| redis | 6379 | 会话缓存 |
| milvus-standalone | 19530 | 向量检索 |
| elasticsearch | 9200 | 全文检索 |
| etcd | 2379 | Milvus 元数据 |
| minio | 9000, 9001 | 对象存储 |

## 模型下载

首次启动时，BGE-M3 和 BGE-Reranker-v2-m3 模型会自动从 HuggingFace Hub 下载（约 4.2GB）。也可手动预下载加速：

```bash
pip install huggingface_hub
python -c "
from huggingface_hub import snapshot_download
snapshot_download('BAAI/bge-m3', local_dir='backend/models/BAAI/bge-m3')
snapshot_download('BAAI/bge-reranker-v2-m3', local_dir='backend/models/BAAI/bge-reranker-v2-m3')
"
```

若 HuggingFace Hub 访问受限，可使用 ModelScope 镜像：

```bash
pip install modelscope
python -c "
from modelscope import snapshot_download
snapshot_download('BAAI/bge-m3', cache_dir='backend/models/BAAI/bge-m3')
snapshot_download('BAAI/bge-reranker-v2-m3', cache_dir='backend/models/BAAI/bge-reranker-v2-m3')
"
```

## 性能说明

- **CPU 推理**：Embedding ~0.3s/条，Reranker ~0.1s/对（15条候选约1.5s）
- **GPU 推理**：修改 `.env` 中 `EMBEDDING_DEVICE=cuda` 和 `RERANKER_DEVICE=cuda` 可大幅提速
- **检索优化**：RRF 融合后截断 15 条再精排，总耗时控制在 3 秒内（不含 LLM 生成）

## License

MIT
