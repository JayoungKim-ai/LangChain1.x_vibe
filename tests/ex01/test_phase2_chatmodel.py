"""Phase 2 테스트: ChatOpenAI — LLM이 응답하는가?"""
from ex01_chain import create_llm


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_llm_은_None이_아니다():
    llm = create_llm()
    assert llm is not None, "create_llm()이 None을 반환합니다"


def test_llm은_ChatOpenAI_인스턴스다():
    from langchain_openai import ChatOpenAI

    llm = create_llm()
    assert isinstance(llm, ChatOpenAI), f"ChatOpenAI가 아닙니다: {type(llm)}"


def test_llm_temperature는_0이다():
    llm = create_llm()
    assert llm.temperature == 0, f"temperature가 0이 아닙니다: {llm.temperature}"


# ── 통합 테스트 (API 호출) ───────────────────────────────

def test_llm_invoke는_AIMessage를_반환한다():
    from langchain_core.messages import AIMessage, HumanMessage

    llm = create_llm()
    response = llm.invoke([HumanMessage(content="안녕")])
    assert isinstance(response, AIMessage), f"AIMessage가 아닙니다: {type(response)}"
    assert len(response.content) > 0, "응답 content가 비어있습니다"
