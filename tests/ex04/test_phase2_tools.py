"""Phase 2 테스트: @tool 데코레이터로 도구가 올바르게 정의되었는가?"""
from langchain_core.tools import BaseTool

from ex04_agent import create_tools


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_tools는_None이_아니다():
    tools = create_tools()
    assert tools is not None, "create_tools()가 None을 반환합니다"


def test_create_tools는_리스트를_반환한다():
    tools = create_tools()
    assert isinstance(tools, list), f"list가 아닙니다: {type(tools)}"
    assert len(tools) == 3, f"3개의 도구를 반환해야 합니다. 현재: {len(tools)}"


def test_모든_도구는_BaseTool이다():
    tools = create_tools()
    for t in tools:
        assert isinstance(t, BaseTool), f"BaseTool이 아닙니다: {type(t)}"


def test_도구_이름이_올바르다():
    tools = create_tools()
    names = [t.name for t in tools]
    for name in ["multiply", "add", "get_company_info"]:
        assert name in names, f"'{name}' 도구가 없습니다. 현재: {names}"


def test_multiply_도구가_동작한다():
    tools = create_tools()
    multiply = [t for t in tools if t.name == "multiply"][0]
    result = multiply.invoke({"a": 7, "b": 8})
    assert result == 56, f"7 * 8 = 56이어야 합니다. 결과: {result}"


def test_add_도구가_동작한다():
    tools = create_tools()
    add = [t for t in tools if t.name == "add"][0]
    result = add.invoke({"a": 100, "b": 200})
    assert result == 300, f"100 + 200 = 300이어야 합니다. 결과: {result}"


def test_get_company_info_도구가_동작한다():
    tools = create_tools()
    info = [t for t in tools if t.name == "get_company_info"][0]
    result = info.invoke({"field": "phone"})
    assert "1234" in result, f"전화번호가 포함되어야 합니다: {result}"


def test_get_company_info_미매칭시_안내를_반환한다():
    tools = create_tools()
    info = [t for t in tools if t.name == "get_company_info"][0]
    result = info.invoke({"field": "address"})
    assert "없습니다" in result, f"안내 메시지가 포함되어야 합니다: {result}"
