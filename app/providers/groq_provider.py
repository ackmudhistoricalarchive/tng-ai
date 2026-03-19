from groq import AsyncGroq

from app.config import settings
from app.providers.base import AIProvider
from app.schemas import ChatRequest, ChatResponse


class GroqProvider(AIProvider):
    def __init__(self) -> None:
        self.client = AsyncGroq(api_key=settings.groq_api_key)

    async def chat(self, request: ChatRequest) -> ChatResponse:
        model = request.model or settings.default_model
        completion = await self.client.chat.completions.create(
            model=model,
            messages=[{"role": m.role, "content": m.content} for m in request.messages],
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
        choice = completion.choices[0]
        usage = None
        if completion.usage:
            usage = {
                "prompt_tokens": completion.usage.prompt_tokens,
                "completion_tokens": completion.usage.completion_tokens,
                "total_tokens": completion.usage.total_tokens,
            }
        return ChatResponse(
            response=choice.message.content or "",
            model=model,
            provider="groq",
            usage=usage,
        )
