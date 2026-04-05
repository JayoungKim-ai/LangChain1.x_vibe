"""Phase 2 테스트: 의도 분류 스키마 — UserIntent Pydantic 모델이 올바른가?"""
from ex08_router import create_intent_schema


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_intent_schema는_None이_아니다():
    result = create_intent_schema()
    assert result is not None, "create_intent_schema()가 None을 반환합니다"


def test_결과는_클래스다():
    result = create_intent_schema()
    assert isinstance(result, type), f"클래스가 아닙니다: {type(result)}"


def test_BaseModel을_상속한다():
    from pydantic import BaseModel

    result = create_intent_schema()
    assert issubclass(result, BaseModel), f"BaseModel을 상속하지 않습니다: {result.__bases__}"


def test_intent_필드가_있다():
    result = create_intent_schema()
    assert "intent" in result.model_fields, "intent 필드가 없습니다"


def test_confidence_필드가_있다():
    result = create_intent_schema()
    assert "confidence" in result.model_fields, "confidence 필드가 없습니다"


def test_reasoning_필드가_있다():
    result = create_intent_schema()
    assert "reasoning" in result.model_fields, "reasoning 필드가 없습니다"


def test_유효한_intent로_인스턴스를_생성할_수_있다():
    UserIntent = create_intent_schema()
    instance = UserIntent(
        intent="document_qa",
        confidence=0.95,
        reasoning="제품 관련 질문",
    )
    assert instance.intent == "document_qa"
    assert instance.confidence == 0.95
    assert instance.reasoning == "제품 관련 질문"


def test_4가지_intent가_모두_허용된다():
    UserIntent = create_intent_schema()
    valid_intents = ["document_qa", "calculation", "contact", "general"]
    for intent_val in valid_intents:
        instance = UserIntent(
            intent=intent_val,
            confidence=0.8,
            reasoning="테스트",
        )
        assert instance.intent == intent_val, f"{intent_val} 의도가 허용되지 않습니다"
