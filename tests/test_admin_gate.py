"""관리자 경로 보호(admin_gate) 테스트 — 문서 업로드 포함."""
import pytest

from app.services.admin_gate import evaluate, is_gated_path


@pytest.mark.parametrize("path", [
    "/llama/upload",
    "/llama/upload/",
    "//llama//upload",             # 중복 슬래시
    "/llama/x/../upload",          # 점 경로
    "/llama/admin/rag-config",
    "/llama/admin/ask",
    "/llama/finetune/start",
    "/llama/debug/milvus/by-doc",
    "/llama/docs",
    "/llama/files/purge",
])
def test_gated_paths(path):
    assert is_gated_path(path)


@pytest.mark.parametrize("path", [
    "/llama/ask",
    "/llama/java/convert-and-index",   # 홈페이지 WAS 연계는 별도(내부 토큰·Gateway 규칙)
    "/llama/job/abc",
    "/llama/jobs",
    "/llama/rag/docs",
    "/llama/files",
    "/llama/stt/transcribe",
    "/llama/healthz",
    "/llama/uploads",                  # 접두사만 같은 다른 경로
])
def test_open_paths(path):
    assert not is_gated_path(path)


def test_evaluate_requires_matching_secret(monkeypatch):
    monkeypatch.delenv("ADMIN_GATE_ENFORCE", raising=False)
    monkeypatch.setenv("ADMIN_GATE_SECRET", "gate-secret-value")
    assert evaluate("gate-secret-value")[0] is True
    assert evaluate("wrong")[:2] == (False, 403)
    assert evaluate("")[:2] == (False, 403)


def test_evaluate_without_secret_fails_closed(monkeypatch):
    monkeypatch.delenv("ADMIN_GATE_ENFORCE", raising=False)
    monkeypatch.delenv("ADMIN_GATE_SECRET", raising=False)
    assert evaluate("anything")[:2] == (False, 503)


# ---------------------------------------------------------------------------
# 메서드별 보호: 같은 경로라도 조회(GET·HEAD·OPTIONS)는 열고, 삭제·수정은 관리자 전용
#   GET    /llama/file/{key}  서명 URL 발급(조회)        → 공개
#   DELETE /llama/file/{key}  MinIO 객체 삭제            → 관리자 전용
# 구현 함수 이름에 기대지 않도록 미들웨어를 직접 호출해 통과 여부(상태코드)로 확인한다.
# ---------------------------------------------------------------------------
import ast
import asyncio
import re
from pathlib import Path

from app.services.admin_gate import AdminGateMiddleware

GATE_SECRET = "gate-secret-value"


def _status(method: str, path: str, header: str = "") -> int:
    """AdminGateMiddleware 를 거친 응답 상태코드. 내부 앱까지 도달하면 200."""
    sent = []

    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    headers = [(b"x-admin-gate", header.encode("latin-1"))] if header else []
    scope = {"type": "http", "method": method, "path": path, "headers": headers}
    asyncio.run(AdminGateMiddleware(inner)(scope, receive, send))
    return sent[0]["status"]


@pytest.fixture()
def gate_secret(monkeypatch):
    monkeypatch.delenv("ADMIN_GATE_ENFORCE", raising=False)
    monkeypatch.setenv("ADMIN_GATE_SECRET", GATE_SECRET)


@pytest.mark.parametrize("method,path", [
    ("DELETE", "/llama/file/a.pdf"),
    ("DELETE", "/llama/file/uploaded/a.pdf"),
    ("DELETE", "//llama//file/a.pdf"),          # 중복 슬래시
    ("DELETE", "/llama/x/../file/a.pdf"),       # 점 경로
    ("PUT", "/llama/file/a.pdf"),               # 앞으로 생길 수정 메서드도 관리자 전용
    ("PATCH", "/llama/file/a.pdf"),
    ("POST", "/llama/file/a.pdf"),
])
def test_file_write_methods_require_admin(gate_secret, method, path):
    assert _status(method, path) == 403
    assert _status(method, path, "wrong") == 403
    assert _status(method, path, GATE_SECRET) == 200


@pytest.mark.parametrize("method,path", [
    ("GET", "/llama/file/uploaded/a.pdf"),      # 서명 URL 발급(조회)
    ("HEAD", "/llama/file/uploaded/a.pdf"),
    ("OPTIONS", "/llama/file/uploaded/a.pdf"),  # CORS 사전요청
    ("GET", "/llama/files"),                    # 화면의 파일 목록
    ("GET", "/llama/view/uploaded/a.pdf"),
    ("POST", "/llama/ask"),                     # 화면의 질의
])
def test_read_and_service_requests_stay_open(gate_secret, method, path):
    assert _status(method, path) == 200


def test_gated_prefix_still_blocks_get(gate_secret):
    assert _status("GET", "/llama/admin/rag-config") == 403
    assert _status("DELETE", "/llama/files/purge") == 403


API_DIR = Path(__file__).resolve().parents[1] / "app" / "api"
_WRITE_METHODS = {"delete", "put", "patch"}


def _write_routes():
    """app/api/*.py 의 DELETE·PUT·PATCH 엔드포인트를 (메서드, 실제 경로)로 모은다(모듈 import 없이 AST 로)."""
    routes = []
    for py in sorted(API_DIR.glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        prefix = ""
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "APIRouter":
                for kw in node.keywords:
                    if kw.arg == "prefix" and isinstance(kw.value, ast.Constant):
                        prefix = kw.value.value
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                if (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute)
                        and dec.func.attr in _WRITE_METHODS and dec.args
                        and isinstance(dec.args[0], ast.Constant)):
                    path = re.sub(r"\{[^}]+\}", "x", f"/llama{prefix}{dec.args[0].value}")
                    routes.append((dec.func.attr.upper(), path, f"{py.name}:{dec.lineno}"))
    return routes


def test_every_delete_put_patch_endpoint_is_admin_only(gate_secret):
    """삭제·수정 엔드포인트가 인증 없이 열리지 않도록(2026-11-16 DELETE /llama/file 미인증 발견)."""
    routes = _write_routes()
    assert ("DELETE", "/llama/file/x") in [(m, p) for m, p, _ in routes]   # 수집이 동작하는지
    open_routes = [r for r in routes if _status(r[0], r[1]) != 403]
    assert open_routes == []
