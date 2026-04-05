"""Phase 3 테스트: 모델에 도구 바인딩이 올바른가?"""
from langchain_core.runnables import Runnable

from ex04_agent import create_tool_llm


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_tool_llm은_None이_아니다():
    result = create_tool_llm()
    assert result is not None, "create_tool_llm()이 None을 반환합니다"


def test_tool_llm은_tuple을_반환한다():
    result = create_tool_llm()
    assert isinstance(result, tuple), f"tuple이 아닙니다: {type(result)}"
    assert len(result) == 2, f"2개를 반환해야 합니다 (tools, tool_llm). 현재: {len(result)}"


def test_tools는_리스트다():
    tools, _ = create_tool_llm()
    assert isinstance(tools, list), f"tools가 list가 아닙니다: {type(tools)}"
    assert len(tools) == 3, f"3개의 도구가 있어야 합니다. 현재: {len(tools)}"


def test_tool_llm은_Runnable이다():
    _, tool_llm = create_tool_llm()
    assert isinstance(tool_llm, Runnable), f"Runnable이 아닙니다: {type(tool_llm)}"
