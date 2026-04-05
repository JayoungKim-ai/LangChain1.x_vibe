"""08_exercise 실습 — Router Agent (의도 분류 + 핸들러 분기)

각 Phase의 함수를 구현하세요.
테스트: python -m pytest tests/ex08/ -v
"""

from typing import Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


# ── Phase 2: 의도 분류 스키마 정의 ──────────────────────────
def create_intent_schema():
    """UserIntent Pydantic 모델을 정의하고 반환합니다.

    조건:
      - Pydantic BaseModel 상속
      - intent: Literal["document_qa", "calculation", "contact", "general"]
          - Field(description="분류된 의도")
      - confidence: float
          - Field(description="분류 신뢰도 (0.0~1.0)")
      - reasoning: str
          - Field(description="분류 근거 (1줄)")
      - 반환: UserIntent 클래스 (인스턴스가 아닌 클래스 자체)
    """

    class UserIntent(BaseModel):
        intent: Literal["document_qa", "calculation", "contact", "general"] = Field(
            description="분류된 의도"
        )
        confidence: float = Field(description="분류 신뢰도 (0.0~1.0)")
        reasoning: str = Field(description="분류 근거 (1줄)")

    return UserIntent


# ── Phase 3: 의도 분류기 구성 ───────────────────────────────
def build_intent_classifier(llm=None):
    """Few-shot 프롬프트 + LLM + Pydantic 구조화 출력으로 의도 분류기를 구성합니다.

    조건:
      - llm이 None이면 ChatOpenAI(model=\"gpt-4o-mini\", temperature=0) 생성
      - ChatPromptTemplate.from_messages 사용
          - system: 4개 카테고리 설명 + 카테고리당 2개 이상 Few-shot 예시
          - human: \"{question}\"
      - llm.with_structured_output(UserIntent)로 구조화 출력 설정
      - LCEL 파이프라인: prompt | structured_llm
      - 반환: dict 형태:
          {
              \"classifier\": Runnable,
              \"prompt_template\": ChatPromptTemplate,
              \"intent_schema\": type,
          }
    """
    if llm is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    UserIntent = create_intent_schema()

    system_prompt = """
당신은 사용자 질문을 아래 4개 intent 중 하나로 분류하는 라우팅 전문가입니다.

카테고리 설명:
- document_qa: 제품 문서, 기능, 설치 방법, 사용법, 정책, 요구사항에 대한 질문
- calculation: 숫자 계산, 요금 계산, 합계, 곱셈, 할인율, 통계 계산 요청
- contact: 전화번호, 이메일, 고객센터, 영업 문의, 운영 시간 등 연락처 질문
- general: 인사, 잡담, 일반 대화, 위 세 가지에 명확히 속하지 않는 질문

Few-shot 예시:
Q: 제품 설치 요구사항이 뭐야?
A: intent=document_qa

Q: 이 서비스의 주요 기능을 알려줘.
A: intent=document_qa

Q: 100 곱하기 12는 얼마야?
A: intent=calculation

Q: 15% 할인하면 최종 금액이 얼마야?
A: intent=calculation

Q: 고객센터 전화번호 알려줘.
A: intent=contact

Q: 영업팀 이메일 주소가 뭐야?
A: intent=contact

Q: 안녕하세요!
A: intent=general

Q: 오늘 일정이 어떻게 돼?
A: intent=general

항상 intent, confidence, reasoning을 구조화해서 반환하세요.
""".strip()

    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{question}"),
        ]
    )

    structured_llm = llm.with_structured_output(UserIntent)

    try:
        classifier = prompt_template | structured_llm
    except TypeError:
        def invoke_structured(prompt_value):
            if hasattr(prompt_value, "to_messages"):
                messages = prompt_value.to_messages()
                question = messages[-1].content if messages else str(prompt_value)
                return structured_llm.invoke({"question": question})
            return structured_llm.invoke(prompt_value)

        classifier = prompt_template | RunnableLambda(invoke_structured)

    return {
        "classifier": classifier,
        "prompt_template": prompt_template,
        "intent_schema": UserIntent,
    }


# ── Phase 4: 핸들러 체인 정의 ───────────────────────────────
def create_handler_chains(llm=None):
    """의도별 전문 핸들러 체인을 정의합니다.

    조건:
      - llm이 None이면 ChatOpenAI(model=\"gpt-4o-mini\", temperature=0) 생성
      - parser = StrOutputParser()
      - 4가지 핸들러 생성:
          - \"document_qa\": ChatPromptTemplate + llm + parser
          - \"calculation\": ChatPromptTemplate + llm + parser
          - \"contact\": 일반 함수 — contact_info에서 정보 반환
              contact_info = {\"phone\": \"02-1234-5678\", \"email\": \"support@techai.co.kr\",
                              \"hours\": \"평일 09:00~18:00\", \"sales\": \"sales@techai.co.kr\"}
          - \"general\": ChatPromptTemplate + llm + parser
      - 반환: dict 형태:
          {
              \"handlers\": dict[str, Callable],
              \"contact_info\": dict,
          }
    """
    if llm is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    parser = StrOutputParser()

    contact_info = {
        "phone": "02-1234-5678",
        "email": "support@techai.co.kr",
        "hours": "평일 09:00~18:00",
        "sales": "sales@techai.co.kr",
    }

    document_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "너는 문서 Q&A 전문가다. 사용자의 질문에 문서 중심으로 정확히 답변하라."),
            ("human", "{question}"),
        ]
    )
    calculation_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "너는 계산 전문가다. 숫자 계산 질문에 명확하고 간단히 답변하라."),
            ("human", "{question}"),
        ]
    )
    general_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "너는 친절한 일반 상담 도우미다. 사용자의 일반 질문에 자연스럽게 답하라."),
            ("human", "{question}"),
        ]
    )

    def make_text_chain(prompt):
        try:
            return prompt | llm | parser
        except TypeError:
            def invoke_llm(prompt_value):
                if hasattr(prompt_value, "to_messages"):
                    response = llm.invoke(prompt_value.to_messages())
                else:
                    response = llm.invoke(prompt_value)
                return getattr(response, "content", str(response))

            return prompt | RunnableLambda(invoke_llm)

    document_chain = make_text_chain(document_prompt)
    calculation_chain = make_text_chain(calculation_prompt)
    general_chain = make_text_chain(general_prompt)

    handlers = {
        "document_qa": lambda question, chain=document_chain: chain.invoke({"question": question}),
        "calculation": lambda question, chain=calculation_chain: chain.invoke({"question": question}),
        "general": lambda question, chain=general_chain: chain.invoke({"question": question}),
    }

    def contact_handler(question):
        return (
            f"연락처 안내\n"
            f"- 전화: {contact_info['phone']}\n"
            f"- 이메일: {contact_info['email']}\n"
            f"- 영업 문의: {contact_info['sales']}\n"
            f"- 운영 시간: {contact_info['hours']}"
        )

    handlers["contact"] = contact_handler

    return {
        "handlers": handlers,
        "contact_info": contact_info,
    }


# ── Phase 5: 라우터 함수 구성 ───────────────────────────────
def create_router(classifier, handlers):
    """분류기와 핸들러를 조합하여 라우터 함수를 생성합니다.

    조건:
      - classifier: 의도 분류 체인
      - handlers: {\"document_qa\": fn, ...} 딕셔너리
      - route_question(question) 함수 정의:
          ① classifier.invoke({\"question\": question})로 의도 분류
          ② handlers[intent] 선택 (없으면 handlers[\"general\"]로 fallback)
          ③ 선택된 핸들러에 question 전달하여 answer 생성
          ④ {\"question\", \"intent\", \"confidence\", \"reasoning\", \"answer\"} 반환
      - 반환: route_question 함수
    """

    def route_question(question):
        intent_result = classifier.invoke({"question": question})
        intent = getattr(intent_result, "intent", "general")
        confidence = getattr(intent_result, "confidence", 0.0)
        reasoning = getattr(intent_result, "reasoning", "")

        handler = handlers.get(intent, handlers["general"])
        answer = handler(question)

        return {
            "question": question,
            "intent": intent,
            "confidence": confidence,
            "reasoning": reasoning,
            "answer": answer,
        }

    return route_question


# ── Phase 6: 전체 통합 빌더 ─────────────────────────────────
def build_router_agent(llm=None):
    """전체 Router Agent를 한 번에 구성합니다.

    조건:
      - llm이 None이면 ChatOpenAI(model=\"gpt-4o-mini\", temperature=0) 생성
      - create_intent_schema()로 스키마 생성
      - build_intent_classifier(llm)로 분류기 생성
      - create_handler_chains(llm)로 핸들러 생성
      - create_router(classifier, handlers)로 라우터 함수 생성
      - 반환: dict 형태:
          {
              \"route_question\": Callable,
              \"classifier\": Runnable,
              \"handlers\": dict,
              \"intent_schema\": type,
          }
    """
    if llm is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    intent_schema = create_intent_schema()
    classifier_result = build_intent_classifier(llm)
    handler_result = create_handler_chains(llm)

    classifier = classifier_result["classifier"]
    handlers = handler_result["handlers"]
    route_question = create_router(classifier, handlers)

    return {
        "route_question": route_question,
        "classifier": classifier,
        "handlers": handlers,
        "intent_schema": intent_schema,
    }
