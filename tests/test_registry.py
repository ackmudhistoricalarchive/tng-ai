from unittest.mock import AsyncMock, patch

import pytest

from app.providers.registry import _providers, get_provider


class TestRegistry:
    def setup_method(self):
        _providers.clear()

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="Unknown provider: nope"):
            get_provider("nope")

    @patch("app.providers.registry.GroqProvider")
    def test_get_groq_provider(self, mock_cls):
        provider = get_provider("groq")
        mock_cls.assert_called_once()
        assert provider is mock_cls.return_value

    @patch("app.providers.registry.GroqProvider")
    def test_provider_cached(self, mock_cls):
        p1 = get_provider("groq")
        p2 = get_provider("groq")
        assert p1 is p2
        mock_cls.assert_called_once()
