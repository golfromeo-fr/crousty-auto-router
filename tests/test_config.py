import pytest

from crousty_auto_router import config


@pytest.fixture
def clean_env(monkeypatch):
    for name in ("CROUSTY_API_KEY", "CROUSTY_BASE_URL", "CROUSTY_OPENAI_BASE_URL", "CROUSTY_ROUTER_MODELS",
                 "CROUSTY_HOST", "CROUSTY_PORT", "CROUSTY_IDLE_EXIT"):
        monkeypatch.delenv(name, raising=False)


def test_defaults(clean_env):
    settings = config.Settings.from_env()
    assert settings.base_url == config.DEFAULT_BASE_URL
    assert settings.openai_base_url == config.DEFAULT_OPENAI_BASE_URL
    assert settings.router_models == frozenset({"auto"})
    assert settings.api_key == ""
    assert (settings.host, settings.port) == ("127.0.0.1", 8813)
    assert settings.idle_exit == 0.0


def test_environment_overrides(clean_env, monkeypatch):
    monkeypatch.setenv("CROUSTY_API_KEY", " sk-sp-1 ")
    monkeypatch.setenv("CROUSTY_BASE_URL", "https://example.test/anthropic")
    monkeypatch.setenv("CROUSTY_OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("CROUSTY_ROUTER_MODELS", "auto, second-router ,")
    monkeypatch.setenv("CROUSTY_PORT", "9000")
    monkeypatch.setenv("CROUSTY_IDLE_EXIT", "0.5")

    settings = config.Settings.from_env()

    assert settings.api_key == "sk-sp-1"
    assert settings.base_url == "https://example.test/anthropic"
    assert settings.chat_url == "https://example.test/v1/chat/completions"
    assert settings.router_models == frozenset({"auto", "second-router"})
    assert settings.port == 9000
    assert settings.idle_exit == 0.5


def test_messages_url_accepts_every_root_shape():
    root = "https://example.test/apps/anthropic"
    for base in (root, root + "/", root + "/v1", root + "/v1/messages"):
        assert config.Settings(base_url=base).messages_url == root + "/v1/messages"


@pytest.mark.parametrize("name, value", [
    ("CROUSTY_BASE_URL", "example.test/apps/anthropic"),  # no scheme
    ("CROUSTY_BASE_URL", "https://example.test:port/apps/anthropic"),
    ("CROUSTY_OPENAI_BASE_URL", "http://[::1"),
])
def test_a_base_url_httpx_cannot_send_to_fails_with_a_clear_message(clean_env, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit, match=f"{name} must be an absolute http"):
        config.Settings.from_env()


def test_openai_urls_accept_every_root_shape():
    compatible = "https://example.test/compatible-mode/v1"
    for root in (compatible, compatible + "/", compatible + "/chat/completions", compatible + "/responses"):
        settings = config.Settings(openai_base_url=root)
        assert settings.chat_url == compatible + "/chat/completions"
        assert settings.responses_url == compatible + "/responses"
    for root in ("https://example.test", "https://example.test/v1"):
        assert config.Settings(openai_base_url=root).responses_url == "https://example.test/v1/responses"


def test_display_host_normalizes_bind_all_hosts(clean_env):
    assert config.Settings(host="0.0.0.0").display_host == "127.0.0.1"
    assert config.Settings(host="::").display_host == "127.0.0.1"
    assert config.Settings(host="192.168.1.5").display_host == "192.168.1.5"


def test_bad_port_fails_with_a_clear_message(clean_env, monkeypatch):
    monkeypatch.setenv("CROUSTY_PORT", "88x3")
    with pytest.raises(SystemExit, match="CROUSTY_PORT is not a number: '88x3'"):
        config.Settings.from_env()


def test_bad_idle_exit_fails_with_a_clear_message(clean_env, monkeypatch):
    monkeypatch.setenv("CROUSTY_IDLE_EXIT", "15min")
    with pytest.raises(SystemExit, match="CROUSTY_IDLE_EXIT is not a number: '15min'"):
        config.Settings.from_env()
