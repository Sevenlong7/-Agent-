from typing import Dict, List
from dataclasses import dataclass, field


@dataclass
class CaseInfo:
    """案情结构化信息"""
    case_type: str = ""          # 案件类型（劳动/婚姻/合同/侵权...）
    timeline: str = ""           # 时间线
    parties: str = ""            # 当事人关系
    facts: str = ""              # 已陈述事实
    evidence: str = ""           # 证据情况
    demand: str = ""             # 用户诉求
    missing_fields: List[str] = field(default_factory=list)
    collected_rounds: int = 0

    def is_complete(self) -> bool:
        """判断关键信息是否收集完毕"""
        required = ["case_type", "facts", "demand"]
        return all(
            getattr(self, field) for field in required
        ) and self.collected_rounds >= 2

    def next_question(self) -> str:
        """根据缺失字段生成下一个追问"""
        questions = {
            "timeline": "这件事是什么时候发生的？持续了多久？",
            "parties": "您和对方是什么关系？（如雇主-员工、夫妻、买卖双方等）",
            "evidence": "您目前手上有哪些相关材料？（如合同、聊天记录、工资单等）",
            "demand": "您希望达到什么样的结果？（如赔偿、恢复劳动关系、离婚等）",
            "facts": "请再详细描述一下具体情况？",
        }

        self.missing_fields = [
            f for f in ["timeline", "parties", "evidence", "demand", "facts"]
            if not getattr(self, f)
        ]

        if not self.missing_fields:
            return ""

        field = self.missing_fields[0]
        return questions.get(field, "请补充更多细节。")
