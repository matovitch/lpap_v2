import tocsin

from lpap.runtime import notify


def _clear(monkeypatch):
    for key in (
        "PUSHOVER_TOKEN",
        "PUSHOVER_USER",
        "TOCSIN_WEBHOOK_URL",
        "TOCSIN_WEBHOOK_SECRET",
        "TOCSIN_CONFIG",
        "TOCSIN_SOURCE",
    ):
        monkeypatch.delenv(key, raising=False)


def test_disabled_without_credentials(monkeypatch):
    _clear(monkeypatch)
    assert notify.enabled() is False
    assert notify.send("title", "message") is False


def test_enabled_with_pushover(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("PUSHOVER_TOKEN", "token")
    monkeypatch.setenv("PUSHOVER_USER", "user")
    assert notify.enabled() is True


def test_enabled_with_webhook(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("TOCSIN_WEBHOOK_URL", "http://example.invalid")
    monkeypatch.setenv("TOCSIN_WEBHOOK_SECRET", "secret")
    assert notify.enabled() is True


def test_incomplete_credentials_are_disabled(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("PUSHOVER_TOKEN", "token")
    assert notify.enabled() is False


def test_picks_up_env_after_inject(monkeypatch):
    _clear(monkeypatch)
    assert notify.enabled() is False
    monkeypatch.setenv("PUSHOVER_TOKEN", "token")
    monkeypatch.setenv("PUSHOVER_USER", "user")
    assert notify.enabled() is True


def test_send_returns_true_on_success(monkeypatch):
    _clear(monkeypatch)
    seen = []

    def backend(event):
        seen.append(event)

    backend.__name__ = "fake"
    monkeypatch.setattr(
        tocsin.Tocsin,
        "from_env",
        classmethod(lambda cls, *, source=None: tocsin.Tocsin(backend, source=source)),
    )
    assert notify.send("done", "valA 3.71e-3", priority=1) is True
    event = seen[0]
    assert event["title"] == "done"
    assert event["message"] == "valA 3.71e-3"
    assert event["priority"] == 1
    assert event["source"] == "lpap"


def test_send_never_raises(monkeypatch):
    _clear(monkeypatch)

    def backend(event):
        raise RuntimeError("boom")

    backend.__name__ = "fake"
    monkeypatch.setattr(
        tocsin.Tocsin,
        "from_env",
        classmethod(lambda cls, *, source=None: tocsin.Tocsin(backend, source=source)),
    )
    assert notify.send("title", "message") is False
