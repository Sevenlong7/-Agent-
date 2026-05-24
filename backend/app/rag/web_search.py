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
        if not self.api_key or self.api_key.startswith("your-"):
            return []

        # 添加法律相关限定
        legal_query = f"{query} 法律法规 中国"

        async with httpx.AsyncClient(timeout=5) as client:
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
