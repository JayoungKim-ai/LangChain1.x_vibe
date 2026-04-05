"""03_exercise 실습 — LCEL 파이프라인 (Runnable 조합)

각 Phase의 함수를 구현하세요.
테스트: python -m pytest tests/ex03/ -v
"""

from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough


# ── Phase 2: RunnablePassthrough + RunnableParallel ──────
def create_passthrough_chain():
    """RunnablePassthrough + RunnableParallel을 조합한 체인을 반환합니다.

    조건:
      - RunnableParallel로 구성
      - "original" 키: RunnablePassthrough() — 입력 그대로 통과
      - "length" 키: RunnableLambda(len) — 입력 문자열 길이 계산
      - 반환: Runnable (invoke 시 dict 반환)

    사용 예시:
      chain = create_passthrough_chain()
      chain.invoke("hello")
      # → {"original": "hello", "length": 5}
    """
    return RunnableParallel(
      original=RunnablePassthrough(),
      length=RunnableLambda(len),
    )


# ── Phase 3: RunnableLambda 후처리 ──────────────────────
def create_lambda_processor():
    """RunnableLambda로 후처리 함수를 체인에 삽입합니다.

    조건:
      - add_badge(text: str) -> str 함수 정의:
        - "확인 불가" 또는 "없" 포함 시 "⚠️ {text}" 반환
        - 그 외 "✅ {text}" 반환
      - RunnableLambda(add_badge)로 변환
      - 반환: (add_badge, runnable) 튜플

    사용 예시:
      add_badge, runnable = create_lambda_processor()
      add_badge("정상 답변")      # → "✅ 정상 답변"
      runnable.invoke("문서 없음") # → "⚠️ 문서 없음"
    """
    def add_badge(text: str) -> str:
      if "확인 불가" in text or "없" in text:
        return f"⚠️ {text}"
      return f"✅ {text}"

    return add_badge, RunnableLambda(add_badge)


# ── Phase 4: RAG 구성 요소 ──────────────────────────────
def create_rag_components():
    """미니 RAG 파이프라인의 구성 요소를 생성합니다.

    조건:
      - fake_retriever(question: str) -> str 함수 정의:
        - "설치" 키워드 → "설치 방법: Python 3.12 이상 설치 후 pip install langchain 실행."
        - "가격" 키워드 → "요금제: 기본 플랜 월 $29, 프로 플랜 월 $99."
        - 매칭 실패 → "관련 문서 없음"
      - rag_prompt: ChatPromptTemplate 생성
        - system: "아래 참고 문서를 기반으로 질문에 답변해줘. 문서에 없는 내용은 '확인 불가'라고 답해."
        - human: "참고 문서:\n{context}\n\n질문: {question}"
      - 반환: (fake_retriever, rag_prompt) 튜플
    """
    def fake_retriever(question: str) -> str:
      if "설치" in question:
        return "설치 방법: Python 3.12 이상 설치 후 pip install langchain 실행."
      if "가격" in question:
        return "요금제: 기본 플랜 월 $29, 프로 플랜 월 $99."
      return "관련 문서 없음"

    rag_prompt = ChatPromptTemplate.from_messages(
      [
        ("system", "아래 참고 문서를 기반으로 질문에 답변해줘. 문서에 없는 내용은 '확인 불가'라고 답해."),
        ("human", "참고 문서:\n{context}\n\n질문: {question}"),
      ]
    )

    return fake_retriever, rag_prompt


# ── Phase 5: 미니 RAG 체인 조립 ─────────────────────────
def create_rag_chain():
    """미니 RAG 체인을 조립합니다.

    조건:
      - create_rag_components()로 fake_retriever, rag_prompt 획득
      - RunnableParallel(
            context=RunnableLambda(fake_retriever),
            question=RunnablePassthrough()
        )
      - ChatOpenAI(model="gpt-4o-mini", temperature=0)
      - StrOutputParser()
      - 체인: parallel | rag_prompt | llm | parser
      - 반환: Runnable (체인)
    """
    fake_retriever, rag_prompt = create_rag_components()
    parallel = RunnableParallel(
      context=RunnableLambda(fake_retriever),
      question=RunnablePassthrough(),
    )
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    parser = StrOutputParser()
    return parallel | rag_prompt | llm | parser


# ── Phase 6: 향상된 파이프라인 ──────────────────────────
def create_enhanced_pipeline():
    """전처리/후처리가 포함된 향상된 파이프라인을 생성합니다.

    조건:
      - preprocess(text: str) -> str: 앞뒤 공백 제거 + "?" 없으면 끝에 "?" 추가
      - postprocess(text: str) -> str:
        - "확인 불가" 또는 "없" 포함 → "⚠️ " 접두사
        - 그 외 → "✅ " 접두사
      - pipeline:
          RunnableLambda(preprocess)
          | RunnableParallel(context=retriever, question=passthrough)
          | rag_prompt | llm | parser
          | RunnableLambda(postprocess)
      - 반환: (preprocess, postprocess, pipeline) 튜플
    """
    def preprocess(text: str) -> str:
      normalized = text.strip()
      if not normalized.endswith("?"):
        normalized = f"{normalized}?"
      return normalized

    def postprocess(text: str) -> str:
      if "확인 불가" in text or "없" in text:
        return f"⚠️ {text}"
      return f"✅ {text}"

    fake_retriever, rag_prompt = create_rag_components()
    retriever = RunnableLambda(fake_retriever)
    passthrough = RunnablePassthrough()
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    parser = StrOutputParser()
    pipeline = (
      RunnableLambda(preprocess)
      | RunnableParallel(context=retriever, question=passthrough)
      | rag_prompt
      | llm
      | parser
      | RunnableLambda(postprocess)
    )

    return preprocess, postprocess, pipeline
