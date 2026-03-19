from fastapi import FastAPI, HTTPException

from app.config import settings
from app.providers.registry import get_provider
from app.schemas import ChatRequest, ChatResponse

app = FastAPI(title="TNG AI Service", version="0.1.0")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    provider_name = request.provider or settings.default_provider
    try:
        provider = get_provider(provider_name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        return await provider.chat(request)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Provider error: {e}")
