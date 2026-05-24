import json
import asyncio

from fastapi import APIRouter, HTTPException
from sse_starlette.sse import EventSourceResponse

from ..schemas.chat import ChatRequest
from ..rag.query_process import QueryProcessor
from ..rag.retrieval import MultiRouteRetriever
from ..rag.fusion import fuse_and_deduplicate
from ..rag.reranker import Reranker
from ..rag.web_search import WebSearcher
from ..llm.deepseek import LLMClient

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])

query_processor = QueryProcessor()
retriever = MultiRouteRetriever()
reranker = Reranker()
llm_client = LLMClient()
web_searcher = WebSearcher()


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
            # 1. Query处理（并行执行 rewrite 和 HyDE）
            rewrite, hyde_text = await asyncio.gather(
                query_processor.rewrite_query(request.message),
                query_processor.generate_hyde(request.message),
            )

            # 2. 多路召回
            all_results = await retriever.retrieve_all(
                request.message, rewrite, hyde_text
            )

            # 手动分出三路（retrieve_all 已合并，按 route 标记分开）
            dense = [r for r in all_results if r.route == "dense"]
            sparse = [r for r in all_results if r.route == "sparse"]
            exact = [r for r in all_results if r.route == "exact"]

            # 3. RRF融合 + 去重
            fused = fuse_and_deduplicate(dense, sparse, exact)

            # 4. 重排序
            top_k_results = reranker.rerank(request.message, fused, top_k=10)

            # 5. 收集 references 用于返回给前端展示
            references = [
                {
                    "source": r.source.rsplit("/", 1)[-1] if r.source else "未知",
                    "article_number": r.article_number,
                    "content": r.content[:300],
                }
                for r in top_k_results[:10]
            ]

            # 如果本地检索分数过低，触发联网搜索
            if not top_k_results or top_k_results[0].score < 0.5:
                web_results = await web_searcher.search(request.message, top_k=5)
                web_chunks = web_searcher.to_chunks(web_results)
                for wc in web_chunks:
                    references.append({
                        "source": "联网搜索",
                        "article_number": "",
                        "content": wc[:300],
                    })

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
