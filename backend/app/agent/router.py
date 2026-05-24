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
