from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="法律咨询智能助手", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from .api.chat import router as chat_router
from .api.history import router as history_router

app.include_router(chat_router)
app.include_router(history_router)


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "legal-consultation-agent"}
