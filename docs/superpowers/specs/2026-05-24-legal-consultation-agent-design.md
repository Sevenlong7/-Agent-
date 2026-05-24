# 法律咨询智能问答 Agent — 开发方案设计文档

**日期：** 2026-05-24  
**状态：** 已确认，待实施

---

## 1. 项目概述

开发一个面向普通用户的**中国综合法律咨询智能问答系统**，覆盖劳动法、婚姻家庭、合同纠纷、消费者权益、房产、交通事故等常见民生法律领域。

### 核心目标

- 用户用自然语言描述法律问题，Agent 给出专业、有法条引用的回答
- 支持多轮追问和案情引导，逐步深入收集信息后再分析
- 知识溯源：每个回答附带引用法条，用户可自行核实
- 私有化部署，数据不出服务器

### 非目标（v1 不做）

- 法律文书生成（起诉状、合同等）— 留 v2
- 律师在线对接/转人工 — 留 v2
- 多法域支持 — 仅中国法律

---

## 2. 产品形态

**API 服务 + 前端界面**

- 后端 FastAPI 提供 RESTful API + SSE 流式响应
- 前端 Vue3 + Naive UI，对话界面
- 容器化部署（Docker Compose 一键启动）

---

## 3. 系统总体架构

```
┌─────────────────────────────────────────────────────────────┐
│                      前端展示层 (Vue3 + Naive UI)             │
│   对话界面  │  历史记录  │  法条引用高亮  │  反馈入口          │
└──────────────────────┬──────────────────────────────────────┘
                       │ HTTP/SSE (流式)
┌──────────────────────▼──────────────────────────────────────┐
│                    API 网关层 (FastAPI)                       │
│   鉴权  │  限流  │  请求路由  │  日志  │  SSE 流式响应        │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│                    Agent 编排层 (LangChain)                   │
│                                                              │
│  ┌──────────┐   ┌──────────┐   ┌──────────────────────┐    │
│  │ 意图识别  │   │ 案情引导  │   │  多路召回 RAG + 重排   │    │
│  │ Router   │   │ Collector│   │  RetrievalQA Chain   │    │
│  └──────────┘   └──────────┘   └──────────┬───────────┘    │
└───────────────────────────────────────────┼─────────────────┘
                                            │
┌───────────────────────────────────────────┼─────────────────┐
│                         数据 & 检索层                        │
│  ┌────────────┐  ┌────────────┐  ┌───────▼──────────────┐  │
│  │ 向量数据库  │  │ 搜索引擎    │  │  会话存储 (Redis)     │  │
│  │ (Milvus)   │  │ (ES/BM25)  │  │                      │  │
│  └────────────┘  └────────────┘  └──────────────────────┘  │
│  ┌────────────┐  ┌────────────┐  ┌──────────────────────┐  │
│  │ 联网搜索    │  │ MySQL      │  │  MinIO (文档存储)     │  │
│  └────────────┘  └────────────┘  └──────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### 请求主链路

```
用户提问 → 意图识别 → [法律咨询] → Query改写 → HyDE生成
    → 多路并行召回(向量+BM25+精确匹配)
    → RRF融合去重 → BGE-Reranker重排序 → top10候选
    → 拼接 Prompt → LLM流式生成 → 法条引用格式化 → SSE推送前端
```

---

## 4. 核心技术选型

| 层次 | 组件 | 选型理由 |
|------|------|---------|
| 后端框架 | FastAPI (Python 3.11+) | 原生 SSE、异步、自动 API 文档 |
| Agent 编排 | LangChain + LangGraph | RAG Chain、Memory、Prompt Template |
| 向量数据库 | Milvus Lite→Milvus Standalone | 私有部署、国产开源、性能强 |
| 全文检索 | Elasticsearch 8.x (BM25) | Sparse 召回 + jieba 中文分词 |
| Embedding | BGE-M3 (BAAI) | 中文法律文本 SOTA，本地部署 |
| Re-ranker | BGE-Reranker-v2-m3 | 8192 token，中文法律场景好 |
| LLM 主模型 | DeepSeek-V3 | 国产合规，中文法律理解强 |
| LLM 备用 | 通义千问-Max | 双路备份 |
| 结构化存储 | MySQL 8.0 | 用户、会话、反馈、知识库元数据 |
| 缓存/会话 | Redis 7 | 对话上下文、限流计数器 |
| 对象存储 | MinIO | 私有化文档存储（原始 PDF/Word） |
| 前端 | Vue3 + Naive UI + TypeScript | 轻量、类型安全 |
| 容器化 | Docker Compose | 全组件编排，一键部署 |

---

## 5. RAG 检索增强架构（重点）

### 5.1 查询处理层

| 环节 | 技术 | 说明 |
|------|------|------|
| 意图识别 | LLM few-shot 分类器 | 区分法律咨询/闲聊/其他，决定是否走 RAG |
| Query 改写 | LLM + 法律术语映射表 | "被开了能赔多少钱" → "劳动合同解除 经济补偿金标准" |
| HyDE | LangChain HypotheticalDocEmbedder | LLM 生成假设性法律分析，用假设文档向量检索 |

### 5.2 多路并行召回

| 路径 | 技术 | top_k | 特点 |
|------|------|-------|------|
| Dense（向量语义） | BGE-M3 + Milvus ANN | 50 | 语义泛化强，主导路 |
| Sparse（关键词） | jieba + BM25 + ES | 30 | 精确匹配法条编号、金额、日期 |
| Exact（精确命中） | 法条编号倒排索引 | 10 | "民法典第1043条" 直接定位 |
| Web（联网兜底） | Search API → Embedding → 加入候选 | 10 | 补充最新法规政策 |

### 5.3 融合去重

- **RRF（Reciprocal Rank Fusion）**：多路打分结果融合，`RRF(d) = Σ 1/(k + rank_i(d))`，k=60
- **SimHash 去重**：汉明距离 < 3 视为重复，保留得分高的

### 5.4 精排

- 模型：**BGE-Reranker-v2-m3**
- 对候选集 (~70 条) 逐条计算 (query, doc) 相关性分数
- 取 top_k=10 送入 LLM 上下文
- 本地 GPU 推理，单条延迟 < 50ms

---

## 6. 核心功能模块

### 6.1 智能问答
- 多路召回 RAG + LLM 流式生成
- 回答中引用法条原文，前端高亮展示
- 无匹配时触发联网搜索

### 6.2 多轮对话
- LangChain ConversationBufferWindowMemory 管理上下文（窗口=10轮）
- 支持追问、澄清、话题切换
- Redis 持久化会话，24h 过期

### 6.3 案情引导
- 用户描述问题后，Agent 识别缺少的关键事实
- 主动追问：时间线、当事人关系、证据情况、诉求
- 使用 LangGraph StateGraph 建模引导流程
- 收集完毕后再给出综合分析

### 6.4 联网搜索
- Bing Search API / SerpAPI
- 触发条件：本地检索最高相似度 < 阈值
- 搜索结果片段 Embedding 后并入候选集，走同一重排流程

### 6.5 历史记录
- MySQL 存储对话历史
- 支持查看、继续、删除

### 6.6 反馈机制
- 每条回答可点赞/点踩
- 反馈数据存入 MySQL，用于后续 Prompt 优化和知识库迭代

---

## 7. 知识库构建

### 数据源
- 法律法规全文（宪法、民法典、刑法、劳动法、公司法等）
- 司法解释与指导意见
- 典型案例裁判要旨
- 标准化合同模板说明

### 构建流程
```
原始文档(PDF/Word/TXT)
    → PyMuPDF/python-docx 解析 → 纯文本
    → 法律文档语义分块 (512 token, overlap=64)
    → BGE-M3 Embedding 向量化
    → Milvus Collection 入库 + ES 索引同步
    → 法条编号倒排索引生成
```

### 分块策略（法律专用）
- 法条级分块：每条法条独立成块
- 案例级分块：每个案例按"案情→争议焦点→裁判要旨"拆分
- 元数据标记：{来源, 生效日期, 是否废止, 法条编号, 所属领域}

---

## 8. 数据与安全

### 会话隔离
- 前端生成 device_id（localStorage），无需注册登录
- 每个 device_id 对应独立会话空间
- Redis key: `session:{device_id}:messages`，TTL 24h

### 私有化部署
- 所有组件 Docker 容器化
- LLM 走 DeepSeek API（公网），其余数据不出服务器
- 可选：LLM 也可替换为本地部署的 vLLM 推理

### 安全约束
- System Prompt 硬声明："本AI建议仅供参考，不构成正式法律意见"
- 高危场景（刑事辩护、重大财产纠纷）追加明确风险提示
- API 限流：单用户 30 req/min
- 输出过滤：拒绝教唆违法、伪造证据等恶意请求

---

## 9. 项目目录结构

```
法律咨询智能助手Agent/
├── backend/
│   ├── app/
│   │   ├── api/              # FastAPI 路由
│   │   │   ├── chat.py       # 对话接口 (SSE)
│   │   │   └── history.py    # 历史记录接口
│   │   ├── core/             # 核心配置
│   │   │   ├── config.py
│   │   │   └── security.py
│   │   ├── agent/            # Agent 编排
│   │   │   ├── router.py     # 意图识别路由
│   │   │   ├── collector.py  # 案情引导收集器
│   │   │   └── graph.py      # LangGraph 状态图
│   │   ├── rag/              # RAG 检索增强
│   │   │   ├── query_process.py   # Query改写/HyDE
│   │   │   ├── retrieval.py       # 多路召回
│   │   │   ├── reranker.py        # 重排序
│   │   │   └── fusion.py          # RRF融合去重
│   │   ├── llm/              # LLM 对接
│   │   │   ├── deepseek.py
│   │   │   └── qwen.py
│   │   ├── models/           # SQLAlchemy 模型
│   │   ├── schemas/          # Pydantic 数据模型
│   │   └── knowledge/        # 知识库构建
│   │       ├── loader.py     # 文档加载解析
│   │       ├── splitter.py   # 语义分块
│   │       └── indexer.py    # Embedding+入库
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── views/Chat.vue    # 对话主界面
│   │   ├── components/       # 消息气泡、法条卡片等
│   │   ├── api/              # Axios 封装 + SSE
│   │   └── store/            # Pinia 状态管理
│   └── Dockerfile
├── docker-compose.yml
├── .env.example
└── docs/
    └── superpowers/
        └── specs/
            └── 2026-05-24-legal-consultation-agent-design.md
```

---

## 10. 开发阶段规划

### P0 — 基础骨架（预计 1-2 天）
- 项目初始化、Docker Compose（MySQL + Redis + Milvus + ES + MinIO）
- FastAPI 骨架 + 健康检查
- Vue3 + Naive UI 骨架 + 基础对话界面
- 环境变量配置

### P1 — 知识库构建（预计 2-3 天）
- 文档加载器（PDF/Word/TXT）
- 法律语义分块器
- BGE-M3 Embedding 集成
- Milvus 入库 + ES 索引 + 法条倒排索引
- 检索 API 验证

### P2 — 核心 RAG 问答（预计 3-4 天）
- Query 处理（意图识别 + 改写 + HyDE）
- 多路并行召回（Dense + Sparse + Exact）
- RRF 融合 + SimHash 去重
- BGE-Reranker 精排
- DeepSeek LLM 对接 + SSE 流式
- 法条引用格式化

### P3 — 多轮对话 + 案情引导（预计 2-3 天）
- Redis 会话管理
- ConversationBufferWindowMemory
- LangGraph 案情引导状态图
- 历史记录 API + MySQL 存储

### P4 — 联网搜索（预计 1-2 天）
- Search API 集成
- 混合检索策略（本地结果不够 → 联网补充）
- 搜索结果 Embedding + 并入重排流程

### P5 — 前端完善 + 反馈 + 部署（预计 2-3 天）
- 完整对话 UI（流式渲染、法条高亮卡片）
- 历史记录管理界面
- 反馈点赞/点踩
- Docker Compose 生产部署配置
- API 文档 + README

---

## 11. API 设计概要

### POST /api/v1/chat/send
- 发送消息，SSE 流式返回
- Request: `{ "message": "...", "session_id": "..." }`
- SSE Event: `{ "token": "...", "references": [...], "done": false }`

### GET /api/v1/chat/history
- 获取历史会话列表
- Query: `?session_id=...&page=1&size=20`

### DELETE /api/v1/chat/history/{session_id}
- 删除指定会话

### POST /api/v1/feedback
- 提交回答反馈
- Body: `{ "message_id": "...", "rating": "up"|"down", "comment": "..." }`

---

## 12. 风险与应对

| 风险 | 应对 |
|------|------|
| 法律信息过时 | 联网搜索补充 + 知识库定期更新机制 |
| LLM 幻觉（编造法条） | RAG 强制引用原文 + 前端展示可核实法条链接 |
| 用户误以为可替代律师 | System Prompt + 每次回答底部固定风险提示 |
| 高并发压力 | Redis 缓存热点问题 + Milvus 索引优化 + 多实例扩容 |
| 知识库质量 | 源头使用官方发布的法律文本，人工审核入库清单 |

---

*文档结束*
