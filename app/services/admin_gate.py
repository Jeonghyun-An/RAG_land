# app/services/admin_gate.py
"""
관리자 전용 경로 보호 (Gateway 가 부여하는 인증값 확인) — 표준 라이브러리만 사용.

배경
  관리·개발·파인튜닝·디버그·API 문서 경로는 관리자 PC 에서만 접근해야 한다.
  Gateway(Nginx)는 관리자 IP 요청에만 비밀 헤더(X-Admin-Gate)를 붙이고, 그 외 요청에서는
  클라이언트가 보낸 같은 이름의 헤더를 제거한다. 이 모듈은 FastAPI 쪽에서 그 값을 한 번 더
  확인해, Gateway 를 거치지 않는 호출(같은 ragnet 의 다른 컨테이너 등)과 Gateway 설정 오류를
  막는다.

환경변수
  ADMIN_GATE_SECRET   Gateway 의 admin_gate*.map 에 넣은 값과 같은 비밀값(예: openssl rand -hex 32)
  ADMIN_GATE_ENFORCE  "1"(기본) 적용 / "0" 경고 로그만 남기고 통과(긴급 복구용)

비밀값이 비어 있으면 보호 대상 경로는 모두 503 으로 거부한다(미설정 상태로 열리지 않도록).
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import posixpath
import re
from typing import Tuple

logger = logging.getLogger(__name__)

API_BASE = "/llama"
GATED_NAMES = (
    "finetune", "admin", "dev", "debug", "milvus", "db",
    "docs", "openapi.json", "generate", "test", "files/purge",
    "upload",   # 문서 업로드(화면 미사용, 문서 등록은 /llama/java 연계) — Gateway 를 거치지 않는 직접 업로드도 차단
)
GATED_PREFIXES = tuple(f"{API_BASE}/{n}" for n in GATED_NAMES)

# 조회(GET·HEAD·OPTIONS)는 공개하고, 그 밖의 메서드(삭제·수정 등)만 관리자 전용인 경로.
#   file : GET /llama/file/{key} 는 서명 URL 발급(조회)이라 열어 두고,
#          DELETE /llama/file/{key}(MinIO 객체 삭제)는 막는다. (2026-11-16 미인증 삭제 발견)
WRITE_GATED_NAMES = ("file",)
WRITE_GATED_PREFIXES = tuple(f"{API_BASE}/{n}" for n in WRITE_GATED_NAMES)
_READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_HEADER = b"x-admin-gate"


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "y"}


def _matches(path: str, prefixes: Tuple[str, ...]) -> bool:
    return any(path == p or path.startswith(p + "/") for p in prefixes)


def _matches_any_form(path: str, prefixes: Tuple[str, ...]) -> bool:
    """원래 경로와, 중복 슬래시·'..' 로 우회하지 못하도록 정리한 경로를 함께 검사한다."""
    path = path or ""
    collapsed = re.sub(r"/+", "/", path)
    return (_matches(path, prefixes) or _matches(collapsed, prefixes)
            or _matches(posixpath.normpath(collapsed), prefixes))


def is_gated_path(path: str) -> bool:
    """모든 메서드가 관리자 전용인 경로 여부."""
    return _matches_any_form(path, GATED_PREFIXES)


def is_gated_request(method: str, path: str) -> bool:
    """이 요청(메서드+경로)이 관리자 전용인지. is_gated_path 에 메서드별 보호 경로를 더한다."""
    if is_gated_path(path):
        return True
    if (method or "").upper() in _READ_METHODS:
        return False
    return _matches_any_form(path, WRITE_GATED_PREFIXES)


def evaluate(header_value: str) -> Tuple[bool, int, str]:
    """(통과 여부, 거부 시 상태코드, 메시지)."""
    enforce = _flag("ADMIN_GATE_ENFORCE", "1")
    secret = os.getenv("ADMIN_GATE_SECRET", "")

    if not secret:
        if enforce:
            return False, 503, "admin gate is not configured"
        logger.warning("[ADMIN_GATE] ADMIN_GATE_SECRET 미설정 — ADMIN_GATE_ENFORCE=0 이라 통과")
        return True, 200, ""

    if header_value and hmac.compare_digest(header_value.encode("utf-8"), secret.encode("utf-8")):
        return True, 200, ""

    if enforce:
        return False, 403, "forbidden"
    logger.warning("[ADMIN_GATE] 인증값 불일치 — ADMIN_GATE_ENFORCE=0 이라 통과")
    return True, 200, ""


class AdminGateMiddleware:
    """순수 ASGI 미들웨어(SSE·백그라운드 작업에 영향이 없도록 BaseHTTPMiddleware 를 쓰지 않음)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and is_gated_request(scope.get("method", ""), scope.get("path", "")):
            value = b""
            for key, val in scope.get("headers", []):
                if key == _HEADER:
                    value = val
                    break
            ok, status, message = evaluate(value.decode("latin-1"))
            if not ok:
                logger.warning("[ADMIN_GATE] 거부 %s %s -> %s", scope.get("method", ""), scope.get("path", ""), status)
                body = json.dumps({"detail": message}).encode("utf-8")
                await send({
                    "type": "http.response.start",
                    "status": status,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode("ascii"))],
                })
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)
