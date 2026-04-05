"""Phase 6 테스트: 에이전트 실행 + 결과 추출이 올바른가?"""
from ex04_agent import run_agent


# ── 단위 테스트 (API 호출 필요) ──────────────────────────

def test_run_agent는_None이_아니다():
    result = run_agent("회사 이름이 뭐야?")
    assert result is not None, "run_agent()가 None을 반환합니다"


def test_run_agent는_dict를_반환한다():
    result = run_agent("회사 이름이 뭐야?")
    assert isinstance(result, dict), f"dict가 아닙니다: {type(result)}"


def test_dict에_필수_키가_있다():
    result = run_agent("회사 이름이 뭐야?")
    for key in ["answer", "num_messages", "tool_used"]:
        assert key in result, f"'{key}' 키가 없습니다: {list(result.keys())}"


def test_회사_정보_질문에_도구를_사용한다():
    result = run_agent("회사 전화번호 알려줘")
    assert result["tool_used"] is True, "도구를 사용해야 합니다"
    assert len(result["answer"]) > 0, "답변이 비어있습니다"


def test_곱셈_질문에_정확한_답을_반환한다():
    result = run_agent("7 곱하기 8은?")
    assert "56" in result["answer"], f"56이 포함되어야 합니다: {result['answer']}"
    assert result["tool_used"] is True, "도구를 사용해야 합니다"
