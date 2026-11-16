"""GPU 메모리 관련 보호 장치 테스트 — 운영(2026-11-16) L40S 46GB 중 45.5GB 사용.

- 문서 처리(OCR·임베딩) 뒤 PyTorch 가 쥐고 있던 GPU 캐시를 돌려준다
- 리랭커: 후보 수는 그대로, GPU 에서는 RERANKER_COMPUTE_BATCH(32)개씩 나눠 계산
- vLLM 이 응답하지 않을 때 같은 모델을 fastapi 프로세스(GPU)에 직접 올리지 않는다
실제 GPU·모델 없이 가짜 객체로 확인한다.
"""
import asyncio
import sys
import types

import pytest

from app.services import gpu_memory


# ---- release_cached_gpu_memory ------------------------------------------------------------
def _fake_torch(monkeypatch, initialized=True, reserved=(3 << 30, 1 << 30), boom=False):
    calls = {"empty": 0}
    seq = list(reserved)

    def memory_reserved():
        return seq[0] if calls["empty"] == 0 else seq[1]

    def empty_cache():
        if boom:
            raise RuntimeError("driver gone")
        calls["empty"] += 1

    cuda = types.SimpleNamespace(is_available=lambda: True, is_initialized=lambda: initialized,
                                 memory_reserved=memory_reserved, empty_cache=empty_cache)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    return calls


def test_release_returns_cached_memory(monkeypatch, capsys):
    calls = _fake_torch(monkeypatch)
    assert gpu_memory.release_cached_gpu_memory("t") == 2 << 30
    assert calls["empty"] == 1
    assert "2.00GiB" in capsys.readouterr().out


def test_release_does_not_start_cuda_in_a_cpu_only_process(monkeypatch):
    calls = _fake_torch(monkeypatch, initialized=False)
    assert gpu_memory.release_cached_gpu_memory("t") == 0
    assert calls["empty"] == 0


def test_release_never_raises(monkeypatch):
    _fake_torch(monkeypatch, boom=True)
    assert gpu_memory.release_cached_gpu_memory("t") == 0


# ---- 문서 처리 뒤 반환 ----------------------------------------------------------------------
jr = pytest.importorskip("app.api.java_router")


def test_java_ingest_releases_gpu_after_success_and_failure(monkeypatch):
    released = []
    monkeypatch.setattr(jr, "release_cached_gpu_memory", lambda tag="": released.append(tag))

    async def ok():
        return "done"

    async def fail():
        raise ValueError("ocr failed")

    async def main():
        await jr._run_in_ingest_thread(ok)
        with pytest.raises(ValueError):
            await jr._run_in_ingest_thread(fail)

    asyncio.run(main())
    assert len(released) == 2


def test_manual_ocr_and_sc_jobs_also_release_gpu(monkeypatch):
    from fastapi import BackgroundTasks

    released = []
    monkeypatch.setattr(jr, "release_cached_gpu_memory", lambda tag="": released.append(tag))
    monkeypatch.setattr(jr, "verify_internal_token", lambda t: True)

    class FakeDB:
        def get_sc_document(self, data_id):
            return {"data_id": data_id}

    monkeypatch.setattr(jr, "DBConnector", FakeDB)
    bt = BackgroundTasks()
    asyncio.run(jr.manual_ocr_and_index(jr.ManualOCRAndIndexRequest(data_id="1", path="a", file_id="f"), bt, "t"))
    asyncio.run(jr.sc_index(jr.SCIndexRequest(data_id="2"), bt, "t"))
    assert [(t.func, t.args[0]) for t in bt.tasks] == [(jr._then_release_gpu, jr.process_manual_ocr_and_index),
                                                      (jr._then_release_gpu, jr.process_sc_index)]

    async def ok():
        return "done"

    async def fail():
        raise ValueError("embed failed")

    async def main():
        assert await jr._then_release_gpu(ok) == "done"
        with pytest.raises(ValueError):
            await jr._then_release_gpu(fail)

    asyncio.run(main())
    assert len(released) == 2


def test_upload_index_job_releases_gpu_on_success(monkeypatch):
    lr = pytest.importorskip("app.api.llama_router")
    released = []
    monkeypatch.setattr(lr, "release_cached_gpu_memory", lambda tag="": released.append(tag))
    monkeypatch.setattr(lr.job_state, "update", lambda *a, **k: None)
    monkeypatch.setenv("RAG_SKIP_IF_UPLOADED", "1")
    assert lr.index_pdf_to_milvus("job-1", "/nope.pdf", None, False, False, "1") is None    # 이미 올라간 파일 → 바로 끝
    assert len(released) == 1


def test_upload_index_job_releases_gpu_even_when_it_fails(monkeypatch):
    lr = pytest.importorskip("app.api.llama_router")
    released = []
    monkeypatch.setattr(lr, "release_cached_gpu_memory", lambda tag="": released.append(tag))

    def boom(*a, **k):
        raise RuntimeError("parse failed")

    monkeypatch.setattr(lr.job_state, "update", boom)
    monkeypatch.setattr(lr.job_state, "fail", lambda *a, **k: None)
    with pytest.raises(RuntimeError):
        lr.index_pdf_to_milvus("job-1", "/nope.pdf", None, False, False, "1")
    assert len(released) == 1


# ---- 리랭커: 후보 수는 그대로, 계산만 나눠서 ------------------------------------------------
from app.services import reranker as rr


class _FakeFlag:
    def __init__(self):
        self.batches = []

    def compute_score(self, pairs, normalize=True, batch_size=None):
        self.batches.append((len(pairs), batch_size))
        return [1.0 / (1 + i) for i in range(len(pairs))]


def test_reranker_scores_every_candidate_in_small_gpu_batches(monkeypatch):
    fake = _FakeFlag()
    monkeypatch.setattr(rr, "_load_flag_reranker", lambda: fake)
    monkeypatch.setattr(rr, "RERANKER_BACKENDS", ["flag"])
    monkeypatch.setattr(rr, "RERANKER_COMPUTE_BATCH", 32)
    cands = [{"chunk": f"text {i}", "score": 0.1} for i in range(128)]          # 운영 풀 크기
    out = rr.rerank("q", cands, top_k=5)
    assert sum(n for n, _ in fake.batches) == 128                                # 후보 128개 모두 계산
    assert {b for _, b in fake.batches} == {32}                                  # GPU 에는 32개씩
    assert len(out) == 5 and all(c["re_backend"] == "flag" for c in out)


def test_ce_backend_uses_the_same_small_gpu_batches(monkeypatch):
    seen = []

    class FakeCE:
        def predict(self, pairs, batch_size=None):
            seen.append((len(pairs), batch_size))
            return [0.5] * len(pairs)

    monkeypatch.setattr(rr, "_load_ce", lambda: FakeCE())
    monkeypatch.setattr(rr, "RERANKER_BACKENDS", ["ce"])
    monkeypatch.setattr(rr, "RERANKER_COMPUTE_BATCH", 7)
    rr.rerank("q", [{"chunk": f"t{i}", "score": 0.1} for i in range(10)], top_k=3)
    assert seen == [(10, 7)]


@pytest.mark.parametrize("value, expected", [(None, 32), ("16", 16), ("abc", 32), ("0", 1), ("", 32)])
def test_compute_batch_setting(monkeypatch, value, expected):
    monkeypatch.setenv("RERANKER_BATCH_SIZE", "128")                  # 후보 수 설정과는 따로 간다
    if value is None:
        monkeypatch.delenv("RERANKER_COMPUTE_BATCH", raising=False)
    else:
        monkeypatch.setenv("RERANKER_COMPUTE_BATCH", value)
    assert rr._compute_batch() == expected


def test_compute_batch_is_wired_to_its_own_setting():
    assert rr.RERANKER_COMPUTE_BATCH == rr._compute_batch()


# ---- vLLM 이 응답하지 않을 때 --------------------------------------------------------------
lm = pytest.importorskip("app.services.llama_model")


@pytest.fixture
def vllm_down(monkeypatch):
    state = {"loaded": []}

    def down(*a, **k):
        raise ConnectionError("Connection error.")

    monkeypatch.setattr(lm, "USE_VLLM", True)
    monkeypatch.setattr(lm, "list_vllm_models", lambda base=None: [])
    monkeypatch.setattr(lm, "chat_complete", down)
    monkeypatch.setattr(lm, "chat_complete_on", down)
    monkeypatch.setattr(lm, "load_model", lambda hf_id: state["loaded"].append(hf_id) or (object(), object()))
    monkeypatch.setattr(lm, "generate_answer", lambda *a, **k: "LOCAL ANSWER")
    monkeypatch.delenv("LLM_LOCAL_FALLBACK", raising=False)
    return state


def test_vllm_down_does_not_load_the_model_into_this_process(vllm_down):
    with pytest.raises(lm.LLMUnavailableError) as ei:
        lm.generate_answer_unified("hi", "gemma-3-12b")
    assert vllm_down["loaded"] == []                          # 예전에는 google/gemma-3-12b-it 를 GPU 에 올렸다
    assert "Connection error" in str(ei.value)
    assert not isinstance(ei.value, RuntimeError)             # /ask 가 Milvus 오류로 안내하지 않게


def test_local_fallback_can_be_turned_on(vllm_down, monkeypatch):
    monkeypatch.setenv("LLM_LOCAL_FALLBACK", "1")
    assert lm.generate_answer_unified("hi", "gemma-3-12b") == "LOCAL ANSWER"
    assert vllm_down["loaded"] == ["google/gemma-3-12b-it"]


def test_served_model_still_answers_through_vllm(vllm_down, monkeypatch):
    monkeypatch.setattr(lm, "list_vllm_models", lambda base=None: ["gemma-3-12b"])
    monkeypatch.setattr(lm, "chat_complete", lambda model, prompt, **k: f"VLLM:{model}")
    assert lm.generate_answer_unified("hi", "gemma-3-12b") == "VLLM:gemma-3-12b"
    assert vllm_down["loaded"] == []


def test_without_vllm_the_local_model_is_used_as_before(vllm_down, monkeypatch):
    monkeypatch.setattr(lm, "USE_VLLM", False)               # 개발 환경(USE_VLLM=0)은 예전처럼 로컬 모델
    assert lm.generate_answer_unified("hi", "gemma-3-12b") == "LOCAL ANSWER"
