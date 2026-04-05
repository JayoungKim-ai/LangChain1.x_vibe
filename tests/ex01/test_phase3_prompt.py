"""Phase 3 테스트: ChatPromptTemplate — 템플릿이 렌더링되는가?"""
from langchain_core.messages import HumanMessage, SystemMessage

from ex01_chain import create_prompt


def test_create_prompt는_None이_아니다():
    prompt = create_prompt()
    assert prompt is not None, "create_prompt()가 None을 반환합니다"


def test_prompt는_ChatPromptTemplate_인스턴스다():
    from langchain_core.prompts import ChatPromptTemplate

    prompt = create_prompt()
    assert isinstance(prompt, ChatPromptTemplate), f"ChatPromptTemplate이 아닙니다: {type(prompt)}"


def test_prompt에_role_변수가_있다():
    prompt = create_prompt()
    assert "role" in prompt.input_variables, f"'role' 변수 없음. 현재: {prompt.input_variables}"


def test_prompt에_question_변수가_있다():
    prompt = create_prompt()
    assert "question" in prompt.input_variables, f"'question' 변수 없음. 현재: {prompt.input_variables}"


def test_format_messages는_2개_메시지를_생성한다():
    prompt = create_prompt()
    messages = prompt.format_messages(role="Python", question="데코레이터란?")
    assert len(messages) == 2, f"메시지 2개여야 합니다 (현재: {len(messages)}개)"


def test_첫번째_메시지는_SystemMessage다():
    prompt = create_prompt()
    messages = prompt.format_messages(role="Python", question="데코레이터란?")
    assert isinstance(messages[0], SystemMessage), f"첫 번째 메시지가 SystemMessage가 아닙니다: {type(messages[0])}"


def test_두번째_메시지는_HumanMessage다():
    prompt = create_prompt()
    messages = prompt.format_messages(role="Python", question="데코레이터란?")
    assert isinstance(messages[1], HumanMessage), f"두 번째 메시지가 HumanMessage가 아닙니다: {type(messages[1])}"


def test_변수가_올바르게_치환된다():
    prompt = create_prompt()
    messages = prompt.format_messages(role="Python", question="데코레이터란?")
    assert "Python" in messages[0].content, "SystemMessage에 'Python'이 포함되지 않았습니다"
    assert "데코레이터" in messages[1].content, "HumanMessage에 '데코레이터'가 포함되지 않았습니다"
