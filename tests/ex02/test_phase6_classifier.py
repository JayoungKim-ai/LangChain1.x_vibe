"""Phase 6 테스트: 의도 분류기 — Enum 기반 분류가 동작하는가?"""
from enum import Enum

from langchain_core.runnables import Runnable

from ex02_structured import create_intent_classifier


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_intent_classifier는_None이_아니다():
    result = create_intent_classifier()
    assert result is not None, "create_intent_classifier()가 None을 반환합니다"


def test_classifier는_tuple을_반환한다():
    result = create_intent_classifier()
    assert isinstance(result, tuple), f"tuple이 아닙니다: {type(result)}"
    assert len(result) == 3, f"3개를 반환해야 합니다 (IntentType, UserIntent, chain). 현재: {len(result)}"


def test_IntentType은_Enum이다():
    IntentType, _, _ = create_intent_classifier()
    assert issubclass(IntentType, Enum), f"Enum이 아닙니다: {IntentType}"


def test_IntentType에_4가지_의도가_있다():
    IntentType, _, _ = create_intent_classifier()
    values = [e.value for e in IntentType]
    for intent in ["question", "request", "complaint", "greeting"]:
        assert intent in values, f"'{intent}'가 IntentType에 없습니다. 현재: {values}"


def test_chain은_Runnable이다():
    _, _, chain = create_intent_classifier()
    assert isinstance(chain, Runnable), f"chain이 Runnable이 아닙니다: {type(chain)}"


# ── 통합 테스트 (API 호출) ───────────────────────────────

def test_classifier는_질문을_분류한다():
    IntentType, UserIntent, chain = create_intent_classifier()
    result = chain.invoke("제품 A의 설치 방법을 알고 싶어요")
    assert isinstance(result, UserIntent), f"UserIntent 인스턴스가 아닙니다: {type(result)}"
    assert isinstance(result.intent, IntentType), f"intent가 IntentType이 아닙니다: {type(result.intent)}"
    assert 0.0 <= result.confidence <= 1.0, f"confidence가 범위 밖: {result.confidence}"


def test_classifier는_인사를_분류한다():
    IntentType, UserIntent, chain = create_intent_classifier()
    result = chain.invoke("안녕하세요!")
    assert isinstance(result, UserIntent), f"UserIntent 인스턴스가 아닙니다: {type(result)}"
    assert hasattr(result, "summary"), "summary 속성이 없습니다"
    assert len(result.summary) > 0, "summary가 비어있습니다"
