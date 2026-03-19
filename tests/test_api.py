from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.schemas import ChatResponse


@pytest.fixture
def mock_provider():
    provider = AsyncMock()
    provider.chat.return_value = ChatResponse(
        response="Mocked AI response",
        model="llama-3.3-70b-versatile",
        provider="groq",
        usage={"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
    )
    return provider


class TestHealthEndpoint:
    async def test_health(self):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


class TestChatEndpoint:
    async def test_chat_success(self, mock_provider):
        with patch("app.main.get_provider", return_value=mock_provider):
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                resp = await client.post(
                    "/v1/chat",
                    json={"messages": [{"role": "user", "content": "Hello"}]},
                )
        assert resp.status_code == 200
        data = resp.json()
        assert data["response"] == "Mocked AI response"
        assert data["provider"] == "groq"
        assert data["usage"]["total_tokens"] == 15

    async def test_chat_unknown_provider(self):
        with patch("app.main.get_provider", side_effect=ValueError("Unknown provider: bad")):
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                resp = await client.post(
                    "/v1/chat",
                    json={
                        "messages": [{"content": "hi"}],
                        "provider": "bad",
                    },
                )
        assert resp.status_code == 400
        assert "Unknown provider" in resp.json()["detail"]

    async def test_chat_provider_error(self, mock_provider):
        mock_provider.chat.side_effect = RuntimeError("API down")
        with patch("app.main.get_provider", return_value=mock_provider):
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                resp = await client.post(
                    "/v1/chat",
                    json={"messages": [{"content": "hi"}]},
                )
        assert resp.status_code == 502
        assert "Provider error" in resp.json()["detail"]

    async def test_chat_validation_error(self):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post("/v1/chat", json={})
        assert resp.status_code == 422


class TestIntegration:
    """Integration test: exercises the full stack with a mocked Groq SDK call."""

    @patch("app.providers.groq_provider.AsyncGroq")
    async def test_full_request_flow(self, mock_groq_cls):
        from types import SimpleNamespace

        from app.providers.registry import _providers
        _providers.clear()

        usage = SimpleNamespace(prompt_tokens=8, completion_tokens=12, total_tokens=20)
        message = SimpleNamespace(content="Integration test response")
        choice = SimpleNamespace(message=message)
        completion = SimpleNamespace(choices=[choice], usage=usage)

        mock_client = AsyncMock()
        mock_client.chat.completions.create.return_value = completion
        mock_groq_cls.return_value = mock_client

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/v1/chat",
                json={
                    "messages": [
                        {"role": "system", "content": "You are helpful."},
                        {"role": "user", "content": "What is 2+2?"},
                    ],
                    "model": "llama-3.3-70b-versatile",
                    "temperature": 0.5,
                    "max_tokens": 100,
                },
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["response"] == "Integration test response"
        assert data["model"] == "llama-3.3-70b-versatile"
        assert data["provider"] == "groq"
        assert data["usage"]["total_tokens"] == 20

        # Verify the Groq SDK was called with correct params
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "llama-3.3-70b-versatile"
        assert call_kwargs["temperature"] == 0.5
        assert call_kwargs["max_tokens"] == 100
        assert len(call_kwargs["messages"]) == 2
        assert call_kwargs["messages"][0] == {"role": "system", "content": "You are helpful."}
