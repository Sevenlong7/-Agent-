import asyncio
import json

from fastapi import APIRouter, HTTPException
from sse_starlette.sse import EventSourceResponse

from ..schemas.chat import ChatRequest
from ..rag.query_process import QueryProcessor
from ..rag.retrieval import MultiRouteRetriever
from ..rag.fusion import fuse_and_deduplicate
from ..rag.reranker import Reranker
from ..rag.web_search import WebSearcher
from ..llm.deepseek import LLMClient
from ..core.redis import SessionManager

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])

query_processor = QueryProcessor()
retriever = MultiRouteRetriever()
reranker = Reranker()
llm_client = LLMClient()
web_searcher = WebSearcher()
session_manager = SessionManager()


@router.post("/send")
async def send_message(request: ChatRequest):
    intent = await query_processor.classify_intent(request.message)

    # 非法律咨询直接拒绝
    if intent == "harmful":
        raise HTTPException(status_code=400, detail="请求内容不符合要求")

    # 加载历史对话
    history = await session_manager.get_history(request.session_id)
    await session_manager.add_message(request.session_id, "user", request.message)

    if intent == "chitchat":
        async def chitchat_stream():
            reply = "您好！我是法律咨询助手，请提出您的法律问题，我会尽力为您分析。"
            await session_manager.add_message(request.session_id, "assistant", reply)
            yield {
                "data": json.dumps({
                    "token": reply,
                    "references": [],
                    "done": True,
                }, ensure_ascii=False)
            }
        return EventSourceResponse(chitchat_stream())

    # legal 路径：完整 RAG 流程
    async def legal_stream():
        full_reply = ""
        try:
            # 1. Query处理（并行执行 rewrite 和 HyDE）
            yield {"data": json.dumps({"status": "analyzing"}, ensure_ascii=False)}
            rewrite, hyde_text = await asyncio.gather(
                query_processor.rewrite_query(request.message),
                query_processor.generate_hyde(request.message),
            )

            # 2. 多路召回
            yield {"data": json.dumps({"status": "retrieving"}, ensure_ascii=False)}
            all_results = await retriever.retrieve_all(
                request.message, rewrite, hyde_text
            )

            # 手动分出三路（retrieve_all 已合并，按 route 标记分开）
            dense = [r for r in all_results if r.route == "dense"]
            sparse = [r for r in all_results if r.route == "sparse"]
            exact = [r for r in all_results if r.route == "exact"]

            # 3. RRF融合 + 去重
            fused = fuse_and_deduplicate(dense, sparse, exact)

            # 预筛选：取 RRF 得分最高的 15 条送入 Reranker，大幅减少 CPU 重排序耗时
            fused = fused[:15]

            # 4. 重排序
            yield {"data": json.dumps({"status": "reranking"}, ensure_ascii=False)}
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

            # 如果本地检索返回太少，触发联网搜索
            if len(top_k_results) < 3:
                web_results = await web_searcher.search(request.message, top_k=5)
                web_chunks = web_searcher.to_chunks(web_results)
                for wc in web_chunks:
                    references.append({
                        "source": "联网搜索",
                        "article_number": "",
                        "content": wc[:300],
                    })

            # 6. 流式生成（传入历史对话）
            yield {"data": json.dumps({"status": "generating"}, ensure_ascii=False)}
            async for token in llm_client.generate_answer(
                request.message, top_k_results, history,
            ):
                full_reply += token
                yield {
                    "data": json.dumps({
                        "token": token,
                        "references": references,
                        "done": False,
                    }, ensure_ascii=False)
                }

            # 保存 AI 回复到历史
            if full_reply:
                await session_manager.add_message(request.session_id, "assistant", full_reply)

            # 发送完成信号
            yield {
                "data": json.dumps({
                    "token": "",
                    "references": references,
                    "done": True,
                }, ensure_ascii=False)
            }

        except Exception as e:
            if full_reply:
                await session_manager.add_message(request.session_id, "assistant", full_reply)
            yield {
                "data": json.dumps({
                    "token": "",
                    "references": [],
                    "done": True,
                    "error": str(e),
                }, ensure_ascii=False)
            }

    return EventSourceResponse(legal_stream())
