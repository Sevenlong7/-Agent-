from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=5000)
    session_id: str = Field(..., min_length=1)


class ChatSSEEvent(BaseModel):
    token: str = ""
    references: list[dict] = []
    done: bool = False
    error: str = ""
