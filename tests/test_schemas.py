from app.schemas import ChatRequest, ChatResponse, Message


class TestMessage:
    def test_defaults(self):
        msg = Message(content="hello")
        assert msg.role == "user"
        assert msg.content == "hello"

    def test_custom_role(self):
        msg = Message(role="system", content="you are helpful")
        assert msg.role == "system"


class TestChatRequest:
    def test_minimal(self):
        req = ChatRequest(messages=[Message(content="hi")])
        assert len(req.messages) == 1
        assert req.model is None
        assert req.provider is None
        assert req.temperature == 0.7
        assert req.max_tokens == 1024

    def test_full(self):
        req = ChatRequest(
            messages=[Message(role="user", content="hi")],
            model="llama-3.3-70b-versatile",
            provider="groq",
            temperature=0.5,
            max_tokens=512,
        )
        assert req.model == "llama-3.3-70b-versatile"
        assert req.provider == "groq"
        assert req.temperature == 0.5
        assert req.max_tokens == 512


class TestChatResponse:
    def test_with_usage(self):
        resp = ChatResponse(
            response="hello",
            model="test-model",
            provider="groq",
            usage={"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        )
        assert resp.response == "hello"
        assert resp.usage["total_tokens"] == 8

    def test_without_usage(self):
        resp = ChatResponse(response="hi", model="m", provider="groq")
        assert resp.usage is None
