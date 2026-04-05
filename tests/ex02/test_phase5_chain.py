"""Phase 5 테스트: 감정분석 체인 — 프롬프트 + 구조화 LLM이 동작하는가?"""
from langchain_core.runnables import Runnable

from ex02_structured import create_sentiment_chain


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_sentiment_chain은_None이_아니다():
    chain = create_sentiment_chain()
    assert chain is not None, "create_sentiment_chain()이 None을 반환합니다"


def test_sentiment_chain은_Runnable이다():
    chain = create_sentiment_chain()
    assert isinstance(chain, Runnable), f"Runnable이 아닙니다: {type(chain)}"


# ── 통합 테스트 (API 호출) ───────────────────────────────

def test_sentiment_chain은_긍정_감정을_분석한다():
    chain = create_sentiment_chain()
    result = chain.invoke({"text": "이 제품 정말 대박이에요! 강추합니다"})
    assert hasattr(result, "label"), "label 속성이 없습니다"
    assert hasattr(result, "score"), "score 속성이 없습니다"
    assert hasattr(result, "reason"), "reason 속성이 없습니다"


def test_sentiment_chain은_부정_감정도_분석한다():
    chain = create_sentiment_chain()
    result = chain.invoke({"text": "배송이 너무 늦어서 실망이에요"})
    assert hasattr(result, "label"), "label 속성이 없습니다"
    assert isinstance(result.label, str), f"label이 str이 아닙니다: {type(result.label)}"
    assert len(result.reason) > 0, "reason이 비어있습니다"
