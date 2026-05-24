from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete

from ..models.database import get_db
from ..models.conversation import Conversation, Feedback
from ..core.redis import SessionManager

router = APIRouter(prefix="/api/v1/chat", tags=["history"])
session_manager = SessionManager()


@router.get("/history/{session_id}")
async def get_history(
    session_id: str,
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    """获取历史会话消息"""
    # 先从 Redis 获取最新（热数据）
    redis_history = await session_manager.get_history(session_id)

    # 从 MySQL 获取更早的
    stmt = (
        select(Conversation)
        .where(Conversation.session_id == session_id)
        .order_by(Conversation.created_at.desc())
        .offset((page - 1) * size)
        .limit(size)
    )
    result = await db.execute(stmt)
    db_messages = result.scalars().all()

    return {
        "session_id": session_id,
        "redis_messages": redis_history,
        "db_messages": [
            {
                "role": m.role,
                "content": m.content,
                "references": m.references,
                "created_at": m.created_at.isoformat(),
            }
            for m in reversed(db_messages)
        ],
    }


@router.delete("/history/{session_id}")
async def delete_history(session_id: str, db: AsyncSession = Depends(get_db)):
    """删除会话历史"""
    await session_manager.clear_history(session_id)
    stmt = delete(Conversation).where(Conversation.session_id == session_id)
    await db.execute(stmt)
    await db.commit()
    return {"status": "deleted", "session_id": session_id}


@router.post("/feedback")
async def submit_feedback(
    session_id: str,
    message_index: int,
    rating: str,
    comment: str = "",
    db: AsyncSession = Depends(get_db),
):
    """提交回答反馈"""
    feedback = Feedback(
        session_id=session_id,
        message_index=message_index,
        rating=rating,
        comment=comment,
    )
    db.add(feedback)
    await db.commit()
    return {"status": "ok"}
