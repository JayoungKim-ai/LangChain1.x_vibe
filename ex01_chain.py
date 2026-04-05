"""01_exercise 실습 — LCEL 체인 만들기

각 Phase의 함수를 구현하세요.
테스트: python -m pytest tests/ex01/ -v
"""


# ── Phase 2: ChatOpenAI ─────────────────────────────────
def create_llm():
    """ChatOpenAI 인스턴스를 생성하여 반환합니다.

    조건:
      - model: "gpt-4o-mini"
      - temperature: 0
    """
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model="gpt-4o-mini", temperature=0)


# ── Phase 3: ChatPromptTemplate ─────────────────────────
def create_prompt():
    """ChatPromptTemplate을 생성하여 반환합니다.

    조건:
      - system 메시지: "너는 {role} 전문가야. 항상 한국어로 답해."
      - human 메시지: "{question}"
    """
    from langchain_core.prompts import ChatPromptTemplate

    return ChatPromptTemplate.from_messages(
        [
            ("system", "너는 {role} 전문가야. 항상 한국어로 답해."),
            ("human", "{question}"),
        ]
    )


# ── Phase 4: StrOutputParser ────────────────────────────
def create_parser():
    """StrOutputParser 인스턴스를 생성하여 반환합니다."""
    from langchain_core.output_parsers import StrOutputParser

    return StrOutputParser()


# ── Phase 5: LCEL 체인 ─────────────────────────────────
def create_chain():
    """create_prompt() | create_llm() | create_parser() 체인을 반환합니다."""
    prompt = create_prompt()
    llm = create_llm()
    parser = create_parser()

    return prompt | llm | parser


# ── Phase 6: 전문가 체인 ───────────────────────────────
def create_expert_chain():
    """domain, topic, style 3개 변수를 받는 전문가 체인을 반환합니다.

    조건:
      - system: "{domain} 분야의 전문가" 역할 부여 (한국어 답변 지시)
      - human: "{topic}을 {style} 스타일로 설명해줘"
      - LCEL 체인: prompt | llm | parser
    """
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "너는 {domain} 분야의 전문가야. 항상 한국어로 답해."),
            ("human", "{topic}을 {style} 스타일로 설명해줘"),
        ]
    )
    llm = create_llm()
    parser = create_parser()

    return prompt | llm | parser
