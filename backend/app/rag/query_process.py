from typing import Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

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
