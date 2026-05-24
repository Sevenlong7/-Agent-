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
- 前端: Vue3 + Naive UI + TypeScript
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
