"""Settings: where the Alibaba endpoint lives and how the gateway listens."""
from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_BASE_URL = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/apps/anthropic"
DEFAULT_ROUTER_MODELS = ("auto",)
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8813


@dataclass(frozen=True)
class Settings:
    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""  # empty = forward the key the harness sent
    router_models: frozenset[str] = frozenset(DEFAULT_ROUTER_MODELS)
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ
        models = env.get("CROUSTY_ROUTER_MODELS", "")
        raw_port = env.get("CROUSTY_PORT", "").strip() or str(DEFAULT_PORT)
        try:
            port = int(raw_port)
        except ValueError:
            raise SystemExit(f"CROUSTY_PORT is not a number: {raw_port!r}") from None
        return cls(
            base_url=env.get("CROUSTY_BASE_URL", "").strip() or DEFAULT_BASE_URL,
            api_key=env.get("CROUSTY_API_KEY", "").strip(),
            router_models=frozenset(m.strip() for m in models.split(",") if m.strip())
            or frozenset(DEFAULT_ROUTER_MODELS),
            host=env.get("CROUSTY_HOST", "").strip() or DEFAULT_HOST,
            port=port,
        )

    @property
    def messages_url(self) -> str:
        """A ZCode-style root and an .../v1 root both end at /v1/messages."""
        root = self.base_url.rstrip("/")
        return root + ("/messages" if root.endswith("/v1") else "/v1/messages")

    @property
    def display_host(self) -> str:
        """The address a user can actually paste into a harness (0.0.0.0 is a bind, not a host)."""
        return "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
