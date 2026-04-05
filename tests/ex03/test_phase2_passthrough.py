"""Phase 2 테스트: RunnablePassthrough + RunnableParallel이 올바른가?"""
from langchain_core.runnables import Runnable

from ex03_pipeline import create_passthrough_chain


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_passthrough_chain은_None이_아니다():
    chain = create_passthrough_chain()
    assert chain is not None, "create_passthrough_chain()이 None을 반환합니다"


def test_passthrough_chain은_Runnable이다():
    chain = create_passthrough_chain()
    assert isinstance(chain, Runnable), f"Runnable이 아닙니다: {type(chain)}"


def test_passthrough_chain은_dict를_반환한다():
    chain = create_passthrough_chain()
    result = chain.invoke("hello")
    assert isinstance(result, dict), f"dict가 아닙니다: {type(result)}"


def test_passthrough_chain은_original_키를_포함한다():
    chain = create_passthrough_chain()
    result = chain.invoke("hello")
    assert "original" in result, f"'original' 키 없음. 현재: {list(result.keys())}"


def test_passthrough_chain은_length_키를_포함한다():
    chain = create_passthrough_chain()
    result = chain.invoke("hello")
    assert "length" in result, f"'length' 키 없음. 현재: {list(result.keys())}"


def test_passthrough_chain은_입력을_그대로_보존한다():
    chain = create_passthrough_chain()
    result = chain.invoke("hello")
    assert result["original"] == "hello", f"original이 입력과 다릅니다: {result['original']}"
    assert result["length"] == 5, f"length가 5가 아닙니다: {result['length']}"
