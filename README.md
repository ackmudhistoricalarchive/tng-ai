# TNG AI Service

API service for AI responses, currently supporting Groq with planned Ollama support.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

## Run

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

## API

### POST /v1/chat

```json
{
  "messages": [{"role": "user", "content": "Hello!"}],
  "model": "llama-3.3-70b-versatile",
  "provider": "groq",
  "temperature": 0.7,
  "max_tokens": 1024
}
```

Response:

```json
{
  "response": "Hello! How can I help you?",
  "model": "llama-3.3-70b-versatile",
  "provider": "groq",
  "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18}
}
```

Only `messages` is required — `provider` and `model` default to env var settings.

### GET /health

Returns `{"status": "ok"}`.

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | (required) | Your Groq API key |
| `DEFAULT_PROVIDER` | `groq` | Default AI provider |
| `DEFAULT_MODEL` | `llama-3.3-70b-versatile` | Default model |
