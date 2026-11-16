"""DB 비밀번호는 환경변수로만 받는다 — 코드에 기본값을 두지 않는다(공개 저장소 노출 방지)."""
import re
from pathlib import Path

import pytest

dbc = pytest.importorskip("app.services.db_connector")


def test_no_password_default_in_source():
    src = Path(dbc.__file__).read_text(encoding="utf-8")
    m = re.search(r'getenv\(\s*"CUBRID_PASSWORD"\s*,\s*"([^"]*)"\s*\)', src)
    assert m is not None and m.group(1) == ""


def test_missing_password_fails_clearly_without_trying_to_connect(monkeypatch):
    calls = []
    monkeypatch.delenv("CUBRID_PASSWORD", raising=False)
    monkeypatch.setattr(dbc.CUBRIDdb, "connect", lambda *a, **k: calls.append(k) or object())
    with pytest.raises(RuntimeError, match="CUBRID_PASSWORD"):
        dbc.DBConnector().connect()
    assert calls == []


def test_password_from_environment_is_used(monkeypatch):
    seen = {}

    class FakeConn:
        def cursor(self):
            raise RuntimeError("no cursor in test")

    def fake_connect(dsn, user=None, password=None):
        seen["password"] = password
        return FakeConn()

    monkeypatch.setenv("CUBRID_PASSWORD", "from-env")
    monkeypatch.setattr(dbc.CUBRIDdb, "connect", fake_connect)
    dbc.DBConnector().connect()
    assert seen["password"] == "from-env"
