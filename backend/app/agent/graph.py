from typing import TypedDict, Annotated, List, Dict
import operator

from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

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
