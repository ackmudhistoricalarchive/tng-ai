from abc import ABC, abstractmethod

from app.schemas import ChatRequest, ChatResponse


class AIProvider(ABC):
    """Base class for AI providers."""

    @abstractmethod
    async def chat(self, request: ChatRequest) -> ChatResponse:
        ...
