"""Phase 4 테스트: tool_calls 응답 분석이 올바른가?"""
from ex04_agent import analyze_tool_calls


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_analyze_tool_calls는_None이_아니다():
    result = analyze_tool_calls("안녕하세요")
    assert result is not None, "analyze_tool_calls()가 None을 반환합니다"


def test_analyze_tool_calls는_dict를_반환한다():
    result = analyze_tool_calls("안녕하세요")
    assert isinstance(result, dict), f"dict가 아닙니다: {type(result)}"


def test_dict에_필수_키가_있다():
    result = analyze_tool_calls("안녕하세요")
    for key in ["has_tool_calls", "tool_names", "tool_args", "content"]:
        assert key in result, f"'{key}' 키가 없습니다. 현재: {list(result.keys())}"


# ── 통합 테스트 (API 호출) ───────────────────────────────

def test_곱셈_질문은_multiply를_호출한다():
    result = analyze_tool_calls("7 곱하기 8은?")
    assert result["has_tool_calls"] is True, "곱셈 질문에 tool_calls가 있어야 합니다"
    assert "multiply" in result["tool_names"], f"multiply가 있어야 합니다: {result['tool_names']}"


def test_인사_질문은_도구를_호출하지_않는다():
    result = analyze_tool_calls("안녕하세요!")
    assert result["has_tool_calls"] is False, "인사에는 tool_calls가 없어야 합니다"
    assert len(result["tool_names"]) == 0, f"도구 없어야 합니다: {result['tool_names']}"
    assert len(result["content"]) > 0, "텍스트 응답이 있어야 합니다"
