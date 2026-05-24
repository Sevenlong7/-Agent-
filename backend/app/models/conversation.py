import datetime
from sqlalchemy import Column, String, Text, DateTime, Integer, JSON
from .database import Base


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), nullable=False, index=True)
    role = Column(String(16), nullable=False)  # user / assistant
    content = Column(Text, nullable=False)
    references = Column(JSON, nullable=True)  # 引用的法条
    created_at = Column(DateTime, default=datetime.datetime.now)


class Feedback(Base):
    __tablename__ = "feedbacks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), nullable=False, index=True)
    message_index = Column(Integer, nullable=False)
    rating = Column(String(4), nullable=False)  # up / down
    comment = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.now)
