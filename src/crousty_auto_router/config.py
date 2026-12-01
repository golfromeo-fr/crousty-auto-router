"""Settings: where the Alibaba endpoint lives and how the gateway listens."""
from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlsplit

DEFAULT_BASE_URL = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/apps/anthropic"
DEFAULT_OPENAI_BASE_URL = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
DEFAULT_ROUTER_MODELS = ("auto",)
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8813


def _is_http_url(value: str) -> bool:
    """An absolute http(s) URL with a host: a shape httpx can send a request to."""
    try:
        parts = urlsplit(value)
        parts.port  # a port that is not a number raises ValueError here
    except ValueError:  # that, or "Invalid IPv6 URL"
        return False
    return parts.scheme in ("http", "https") and bool(parts.netloc)


@dataclass(frozen=True)
class Settings:
    base_url: str = DEFAULT_BASE_URL  # Anthropic-compatible root
    openai_base_url: str = DEFAULT_OPENAI_BASE_URL  # OpenAI-compatible root: Chat Completions, Responses
    api_key: str = ""  # empty = forward the key the harness sent
    router_models: frozenset[str] = frozenset(DEFAULT_ROUTER_MODELS)
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    idle_exit: float = 0.0  # minutes without a request before a graceful shutdown (0 = never)

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ
        models = env.get("CROUSTY_ROUTER_MODELS", "")
        raw_port = env.get("CROUSTY_PORT", "").strip() or str(DEFAULT_PORT)
        try:
            port = int(raw_port)
        except ValueError:
            raise SystemExit(f"CROUSTY_PORT is not a number: {raw_port!r}") from None
        raw_idle = env.get("CROUSTY_IDLE_EXIT", "").strip()
        try:
            idle_exit = float(raw_idle) if raw_idle else 0.0
        except ValueError:
            raise SystemExit(f"CROUSTY_IDLE_EXIT is not a number: {raw_idle!r}") from None
        base_url = env.get("CROUSTY_BASE_URL", "").strip() or DEFAULT_BASE_URL
        openai_base_url = env.get("CROUSTY_OPENAI_BASE_URL", "").strip() or DEFAULT_OPENAI_BASE_URL
        for name, value in (("CROUSTY_BASE_URL", base_url), ("CROUSTY_OPENAI_BASE_URL", openai_base_url)):
            if not _is_http_url(value):
                raise SystemExit(f"{name} must be an absolute http(s) URL: {value!r}")
        return cls(
            base_url=base_url,
            openai_base_url=openai_base_url,
            api_key=env.get("CROUSTY_API_KEY", "").strip(),
            router_models=frozenset(m.strip() for m in models.split(",") if m.strip())
            or frozenset(DEFAULT_ROUTER_MODELS),
            host=env.get("CROUSTY_HOST", "").strip() or DEFAULT_HOST,
            port=port,
            idle_exit=idle_exit,
        )

    @property
    def messages_url(self) -> str:
        """A ZCode-style root, an .../v1 root and even the full endpoint URL all end at /v1/messages."""
        root = self.base_url.rstrip("/").removesuffix("/messages")
        return root + ("/messages" if root.endswith("/v1") else "/v1/messages")

    @property
    def openai_root(self) -> str:
        """A bare host, an .../v1 root and even a full endpoint URL all end at .../v1."""
        root = self.openai_base_url.rstrip("/")
        root = root.removesuffix("/chat/completions").removesuffix("/responses")
        return root if root.endswith("/v1") else root + "/v1"

    @property
    def chat_url(self) -> str:
        return self.openai_root + "/chat/completions"

    @property
    def responses_url(self) -> str:
        return self.openai_root + "/responses"

    @property
    def display_host(self) -> str:
        """The address a user can actually paste into a harness (0.0.0.0 is a bind, not a host)."""
        return "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
