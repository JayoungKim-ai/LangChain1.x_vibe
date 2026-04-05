"""Phase 5 테스트: ReAct 에이전트가 올바르게 생성되었는가?"""
from langchain_core.runnables import Runnable

from ex04_agent import create_react_agent


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_react_agent는_None이_아니다():
    agent = create_react_agent()
    assert agent is not None, "create_react_agent()가 None을 반환합니다"


def test_agent는_Runnable이다():
    agent = create_react_agent()
    assert isinstance(agent, Runnable), f"Runnable이 아닙니다: {type(agent)}"


# ── 통합 테스트 (API 호출) ───────────────────────────────

def test_agent는_invoke로_실행할_수_있다():
    from langchain_core.messages import HumanMessage
    agent = create_react_agent()
    result = agent.invoke({"messages": [HumanMessage(content="회사 전화번호 알려줘")]})
    assert "messages" in result, f"'messages' 키가 없습니다: {list(result.keys())}"
    assert len(result["messages"]) > 1, "메시지가 2개 이상이어야 합니다"
