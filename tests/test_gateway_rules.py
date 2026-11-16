"""운영 Gateway(nginx) 규칙 테스트 — 화면 조회 경로(/rag/llama/job·files·view 등)는 GET·HEAD 만 FastAPI 로 전달.

2026-11-16: 조회 경로 location 에 메서드 제한이 없어 `DELETE /rag/llama/file/<이름>` 이 그대로 FastAPI 에
도달했다. app.conf 와 check_gateway_paths.py(같은 규칙을 옮긴 점검 스크립트)를 함께 확인한다.

milvus-docker/ 가 없으면(이미지 안에서 app·tests 만 마운트해 돌릴 때) 건너뛴다.
레포 루트를 마운트하거나 레포 루트에서 `python -m pytest tests` 로 돌리면 실행된다.
"""
import importlib.util
import re
from pathlib import Path

import pytest

GW_DIR = Path(__file__).resolve().parents[1] / "milvus-docker" / "nginx" / "production"
pytestmark = pytest.mark.skipif(not GW_DIR.is_dir(), reason="milvus-docker/nginx/production 없음(마운트 안 됨)")


@pytest.fixture(scope="module")
def gw():
    spec = importlib.util.spec_from_file_location("check_gateway_paths", GW_DIR / "check_gateway_paths.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("method,path", [
    ("DELETE", "/rag/llama/file/a.pdf"),
    ("DELETE", "/rag/llama/file/uploaded%2Fa.pdf"),
    ("POST", "/rag/llama/jobs"),
    ("PUT", "/rag/llama/doc/1"),
    ("PATCH", "/rag/llama/rag/docs"),
    ("DELETE", "/rag/llama/view/a.pdf"),
])
def test_service_paths_block_write_methods(gw, method, path):
    assert gw.classify(method, path, "-")[0] == "block"


@pytest.mark.parametrize("method,path", [
    ("GET", "/rag/llama/files?prefix=uploaded%2F"),
    ("GET", "/rag/llama/job/abc"),
    ("GET", "/rag/llama/rag/docs/by-code?code=x"),
    ("GET", "/rag/llama/download/uploaded/a.pdf"),
    ("HEAD", "/rag/llama/view/uploaded/a.pdf"),
    ("OPTIONS", "/rag/llama/status"),
    ("GET", "/rag/llama/healthz"),
    ("POST", "/rag/llama/ask"),            # 질의·음성 변환은 별도 location(POST 사용)
    ("POST", "/rag/llama/stt/transcribe"),
])
def test_service_paths_allow_reads(gw, method, path):
    assert gw.classify(method, path, "-")[0] == "allow"


def _location_block(conf: str, regex: str) -> str:
    """`location ~ <regex> {` 블록 본문(중괄호 짝 맞춤)."""
    start = conf.find(f"location ~ {regex} {{")
    assert start >= 0, f"app.conf 에 location ~ {regex} 가 없음(점검 스크립트와 불일치)"
    i = conf.index("{", start + len(f"location ~ {regex}"))
    depth = 0
    for j in range(i, len(conf)):
        if conf[j] == "{":
            depth += 1
        elif conf[j] == "}":
            depth -= 1
            if depth == 0:
                return conf[i + 1:j]
    raise AssertionError("location 블록이 닫히지 않음")


def test_app_conf_service_location_restricts_methods(gw):
    conf = (GW_DIR / "app.conf").read_text(encoding="utf-8")
    service = next(rx for name, rx, _ in gw.REGEXES if name == "service")
    body = _location_block(conf, service.pattern)
    lines = [re.sub(r"\s+", " ", ln.split("#", 1)[0]).strip() for ln in body.splitlines()]
    opt = "if ($request_method = OPTIONS) { return 204; }"
    deny = "if ($request_method !~ ^(GET|HEAD)$) { return 405; }"
    assert opt in lines and deny in lines
    assert lines.index(opt) < lines.index(deny)   # OPTIONS 를 먼저 204 로 응답해야 405 에 걸리지 않음
