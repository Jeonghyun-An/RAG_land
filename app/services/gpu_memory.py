# app/services/gpu_memory.py
"""
PyTorch 가 쥐고 있는 GPU 캐시 메모리 돌려주기.

배경 (2026-11-16 운영)
  같은 GPU(L40S 46GB)에 vLLM(34GB)·STT·다른 검색 모델·fastapi 가 함께 올라가 있다. PyTorch 는 계산이 끝난 뒤에도
  그때 쓴 GPU 메모리를 해제하지 않고 다음 계산을 위해 쥐고 있어서(캐시), 문서 OCR·임베딩을 몇 번 처리하고 나면
  fastapi 가 처음 3GB 에서 7GB 까지 불어나 GPU 가 거의 다 찼다.
  문서 처리처럼 가끔 크게 쓰는 작업이 끝나면 쓰지 않는 캐시를 돌려준다(쓰는 중인 메모리는 건드리지 않는다).
"""
from __future__ import annotations

import gc

_REPORT_MIN_BYTES = 64 << 20      # 이보다 적게 돌려주면 로그를 남기지 않는다


def release_cached_gpu_memory(tag: str = "") -> int:
    """쓰지 않는 GPU 캐시를 드라이버에 돌려주고, 돌려준 바이트 수를 알려준다.

    CUDA 를 아직 쓰지 않은 프로세스에서는 아무것도 하지 않는다(CUDA 를 새로 켜지 않는다). 실패해도 예외를 내지 않는다.
    """
    try:
        import torch
        if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            return 0
        gc.collect()                                   # 남은 텐서 참조를 먼저 정리해야 캐시로 돌아간다
        before = torch.cuda.memory_reserved()
        torch.cuda.empty_cache()
        freed = max(0, before - torch.cuda.memory_reserved())
        if freed >= _REPORT_MIN_BYTES:
            print(f"[GPU] {tag} 캐시 {freed / 2**30:.2f}GiB 반환 (남은 예약 {torch.cuda.memory_reserved() / 2**30:.2f}GiB)")
        return freed
    except Exception as e:                             # 정리 실패로 본 작업을 망치지 않는다
        print(f"[GPU] 캐시 반환 실패({tag}): {type(e).__name__}: {e}")
        return 0
