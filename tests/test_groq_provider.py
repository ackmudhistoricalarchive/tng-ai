from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.providers.groq_provider import GroqProvider
from app.schemas import ChatRequest, Message


@pytest.fixture
def mock_groq_response():
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    message = SimpleNamespace(content="Hello there!")
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice], usage=usage)


@pytest.fixture
def mock_groq_response_no_usage():
    message = SimpleNamespace(content="Hi")
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice], usage=None)


class TestGroqProvider:
    @patch("app.providers.groq_provider.AsyncGroq")
    async def test_chat_returns_response(self, mock_groq_cls, mock_groq_response):
        mock_client = AsyncMock()
        mock_client.chat.completions.create.return_value = mock_groq_response
        mock_groq_cls.return_value = mock_client

        provider = GroqProvider()
        request = ChatRequest(messages=[Message(content="hi")])
        result = await provider.chat(request)

        assert result.response == "Hello there!"
        assert result.provider == "groq"
        assert result.usage["total_tokens"] == 15

    @patch("app.providers.groq_provider.AsyncGroq")
    async def test_chat_no_usage(self, mock_groq_cls, mock_groq_response_no_usage):
        mock_client = AsyncMock()
        mock_client.chat.completions.create.return_value = mock_groq_response_no_usage
        mock_groq_cls.return_value = mock_client

        provider = GroqProvider()
        request = ChatRequest(messages=[Message(content="hi")])
        result = await provider.chat(request)

        assert result.response == "Hi"
        assert result.usage is None

    @patch("app.providers.groq_provider.AsyncGroq")
    async def test_chat_uses_request_model(self, mock_groq_cls, mock_groq_response):
        mock_client = AsyncMock()
        mock_client.chat.completions.create.return_value = mock_groq_response
        mock_groq_cls.return_value = mock_client

        provider = GroqProvider()
        request = ChatRequest(
            messages=[Message(content="hi")],
            model="mixtral-8x7b-32768",
        )
        result = await provider.chat(request)

        assert result.model == "mixtral-8x7b-32768"
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "mixtral-8x7b-32768"

    @patch("app.providers.groq_provider.AsyncGroq")
    async def test_chat_passes_parameters(self, mock_groq_cls, mock_groq_response):
        mock_client = AsyncMock()
        mock_client.chat.completions.create.return_value = mock_groq_response
        mock_groq_cls.return_value = mock_client

        provider = GroqProvider()
        request = ChatRequest(
            messages=[Message(role="user", content="hello")],
            temperature=0.3,
            max_tokens=256,
        )
        await provider.chat(request)

        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["temperature"] == 0.3
        assert call_kwargs["max_tokens"] == 256
        assert call_kwargs["messages"] == [{"role": "user", "content": "hello"}]
