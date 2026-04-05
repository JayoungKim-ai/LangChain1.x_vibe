"""02_exercise 실습 — Pydantic 구조화 출력

각 Phase의 함수를 구현하세요.
테스트: python -m pytest tests/ex02/ -v
"""


# ── Phase 2: Pydantic 감정 분석 모델 ─────────────────────
def create_sentiment_model():
    """Sentiment Pydantic 모델 클래스를 정의하여 반환합니다.

    조건:
      - label: str — 감정 레이블 ("긍정"/"부정"/"중립")
      - score: float — 감정 강도 (0.0~1.0)
      - reason: str — 판단 근거 (1줄)
      - 각 필드에 Field(description=...)을 사용
    """
    from pydantic import BaseModel, Field

    class Sentiment(BaseModel):
      label: str = Field(description="감정 레이블 (긍정/부정/중립)")
      score: float = Field(description="감정 강도 (0.0~1.0)")
      reason: str = Field(description="판단 근거 (1줄)")

    return Sentiment


# ── Phase 3: 구조화 출력 LLM ────────────────────────────
def create_structured_llm():
    """ChatOpenAI + with_structured_output(Sentiment)를 생성하여 반환합니다.

    조건:
      - ChatOpenAI(model="gpt-4o-mini", temperature=0) 생성
      - create_sentiment_model()로 얻은 Sentiment 스키마 사용
      - llm.with_structured_output(Sentiment) 반환
    """
    from langchain_openai import ChatOpenAI

    sentiment_model = create_sentiment_model()
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return llm.with_structured_output(sentiment_model)


# ── Phase 4: 중첩 Pydantic 모델 ─────────────────────────
def create_article_models():
    """(KeyPoint, ArticleSummary) 모델 클래스 튜플을 반환합니다.

    조건:
      KeyPoint:
        - title: str — 포인트 제목
        - detail: str — 상세 설명 (1~2줄)
      ArticleSummary:
        - headline: str — 한 줄 헤드라인
        - key_points: List[KeyPoint] — 핵심 포인트 리스트
        - category: str — 카테고리 (기술/경제/사회/문화)
        - importance: int — 중요도 (1~5)
    """
    from typing import List

    from pydantic import BaseModel, Field

    class KeyPoint(BaseModel):
      title: str = Field(description="포인트 제목")
      detail: str = Field(description="상세 설명 (1~2줄)")

    class ArticleSummary(BaseModel):
      headline: str = Field(description="한 줄 헤드라인")
      key_points: List[KeyPoint] = Field(description="핵심 포인트 리스트")
      category: str = Field(description="카테고리")
      importance: int = Field(description="중요도 (1~5)")

    return KeyPoint, ArticleSummary


# ── Phase 5: 감정분석 체인 ──────────────────────────────
def create_sentiment_chain():
    """Few-shot 프롬프트 + 구조화 LLM 체인을 반환합니다.

    조건:
      - system: Few-shot 예시 2개 포함 감정 분석기 역할 지정
      - human: "{text}"
      - 체인: prompt | structured_llm
    """
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
      [
        (
          "system",
          "당신은 한국어 감정 분석기입니다. 입력 문장을 읽고 label(긍정/부정/중립), "
          "score(0.0~1.0), reason(한 줄 근거)을 판단하세요.\n\n"
          "예시 1\n"
          "입력: 이 강의 설명이 친절해서 이해가 잘 됐어요.\n"
          "출력: label=긍정, score=0.93, reason=친절하고 이해가 잘 된다는 표현이 긍정적입니다.\n\n"
          "예시 2\n"
          "입력: 앱이 자꾸 멈추고 오류가 나서 너무 불편해요.\n"
          "출력: label=부정, score=0.91, reason=멈춤과 오류로 인한 불편함이 강한 부정 감정입니다."
        ),
        ("human", "{text}"),
      ]
    )
    return prompt | create_structured_llm()


# ── Phase 6: 의도 분류기 ────────────────────────────────
def create_intent_classifier():
    """(IntentType, UserIntent, chain) 튜플을 반환합니다.

    조건:
      IntentType(str, Enum):
        - QUESTION = "question"
        - REQUEST = "request"
        - COMPLAINT = "complaint"
        - GREETING = "greeting"
      UserIntent(BaseModel):
        - intent: IntentType — 분류된 의도
        - confidence: float — 신뢰도 (0.0~1.0)
        - summary: str — 의도 요약 (1줄)
      chain: llm.with_structured_output(UserIntent)
    """
    from enum import Enum

    from langchain_openai import ChatOpenAI
    from pydantic import BaseModel, Field

    class IntentType(str, Enum):
      QUESTION = "question"
      REQUEST = "request"
      COMPLAINT = "complaint"
      GREETING = "greeting"

    class UserIntent(BaseModel):
      intent: IntentType = Field(description="분류된 의도")
      confidence: float = Field(description="신뢰도 (0.0~1.0)")
      summary: str = Field(description="의도 요약 (1줄)")

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = llm.with_structured_output(UserIntent)
    return IntentType, UserIntent, chain
