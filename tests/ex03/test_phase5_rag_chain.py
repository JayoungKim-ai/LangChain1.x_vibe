"""Phase 5 테스트: 미니 RAG 체인 — 전체 파이프라인이 동작하는가?"""
from langchain_core.runnables import Runnable

from ex03_pipeline import create_rag_chain


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_rag_chain은_None이_아니다():
    chain = create_rag_chain()
    assert chain is not None, "create_rag_chain()이 None을 반환합니다"


def test_rag_chain은_Runnable이다():
    chain = create_rag_chain()
    assert isinstance(chain, Runnable), f"Runnable이 아닙니다: {type(chain)}"


# ── 통합 테스트 (API 호출) ───────────────────────────────

def test_rag_chain은_문자열을_반환한다():
    chain = create_rag_chain()
    result = chain.invoke("설치 방법 알려줘")
    assert isinstance(result, str), f"str이 아닙니다: {type(result)}"
    assert len(result) > 0, "빈 문자열입니다"


def test_rag_chain은_설치_질문에_답한다():
    chain = create_rag_chain()
    result = chain.invoke("설치 요구사항이 뭐야?")
    assert isinstance(result, str), f"str이 아닙니다: {type(result)}"
