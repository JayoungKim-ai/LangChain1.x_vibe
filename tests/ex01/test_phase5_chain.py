"""Phase 5 테스트: LCEL 체인 — 파이프라인이 동작하는가?"""
from ex01_chain import create_chain


def test_create_chain은_None이_아니다():
    chain = create_chain()
    assert chain is not None, "create_chain()이 None을 반환합니다"


def test_chain은_Runnable이다():
    from langchain_core.runnables import Runnable

    chain = create_chain()
    assert isinstance(chain, Runnable), f"Runnable이 아닙니다: {type(chain)}"


def test_chain_invoke는_str을_반환한다():
    chain = create_chain()
    result = chain.invoke({"role": "Python", "question": "리스트란?"})
    assert isinstance(result, str), f"str이 아닙니다: {type(result)}"
    assert len(result) > 0, "결과가 비어있습니다"


def test_chain_batch는_리스트를_반환한다():
    chain = create_chain()
    results = chain.batch([
        {"role": "AI", "question": "LCEL이란?"},
        {"role": "AI", "question": "RAG란?"},
    ])
    assert len(results) == 2, f"결과가 2개여야 합니다 (현재: {len(results)}개)"
    assert all(isinstance(r, str) for r in results), "모든 결과가 str이어야 합니다"


def test_chain_stream은_청크를_생성한다():
    chain = create_chain()
    chunks = list(chain.stream({"role": "AI", "question": "LCEL을 한 문장으로"}))
    assert len(chunks) > 0, "stream이 청크를 생성하지 않았습니다"
    full = "".join(chunks)
    assert len(full) > 0, "stream 전체 결과가 비어있습니다"
