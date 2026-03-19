from pydantic import BaseModel


class Message(BaseModel):
    role: str = "user"
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]
    model: str | None = None
    provider: str | None = None
    temperature: float = 0.7
    max_tokens: int = 1024


class ChatResponse(BaseModel):
    response: str
    model: str
    provider: str
    usage: dict | None = None
