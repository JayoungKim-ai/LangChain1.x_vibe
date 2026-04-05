"""Phase 3 테스트: 구조화 출력 LLM — with_structured_output이 동작하는가?"""
from langchain_core.runnables import Runnable

from ex02_structured import create_structured_llm


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_structured_llm은_None이_아니다():
    sllm = create_structured_llm()
    assert sllm is not None, "create_structured_llm()이 None을 반환합니다"


def test_structured_llm은_Runnable이다():
    sllm = create_structured_llm()
    assert isinstance(sllm, Runnable), f"Runnable이 아닙니다: {type(sllm)}"


# ── 통합 테스트 (API 호출) ───────────────────────────────

def test_structured_llm_invoke는_올바른_필드를_가진다():
    sllm = create_structured_llm()
    result = sllm.invoke("이 강의 정말 유익하고 재미있어요!")
    assert hasattr(result, "label"), "label 속성이 없습니다"
    assert hasattr(result, "score"), "score 속성이 없습니다"
    assert hasattr(result, "reason"), "reason 속성이 없습니다"
    assert isinstance(result.label, str), f"label이 str이 아닙니다: {type(result.label)}"
    assert isinstance(result.score, (int, float)), f"score가 숫자가 아닙니다: {type(result.score)}"
