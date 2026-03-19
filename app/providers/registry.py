from app.providers.base import AIProvider
from app.providers.groq_provider import GroqProvider

_providers: dict[str, AIProvider] = {}


def get_provider(name: str) -> AIProvider:
    if name not in _providers:
        if name == "groq":
            _providers[name] = GroqProvider()
        # Future: add "ollama" here
        else:
            raise ValueError(f"Unknown provider: {name}")
    return _providers[name]
