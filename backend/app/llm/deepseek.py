from typing import AsyncIterator, List, Dict

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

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
- 如果用户的问题是对上一轮回答的追问，结合历史对话理解用户意图后作答
"""

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", LEGAL_SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="history"),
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
        self, query: str, references: List[RetrievalResult], history: List[Dict[str, str]] | None = None,
    ) -> AsyncIterator[str]:
        """流式生成回答"""
        refs_text = self.format_references(references)
        history_messages = [
            (msg["role"], msg["content"])
            for msg in (history or [])
        ]

        chain = ANSWER_PROMPT | self.llm | StrOutputParser()
        async for chunk in chain.astream({
            "query": query,
            "references": refs_text,
            "history": history_messages,
        }):
            yield chunk
