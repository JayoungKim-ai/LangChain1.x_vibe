"""Phase 5 테스트: 라우터 함수 — 분류 → 분기 → 처리가 올바르게 동작하는가?"""
from ex08_router import create_router


# ── FakeClassifier: 테스트용 분류기 ─────────────────────

class FakeIntentResult:
    """분류 결과 모의 객체"""
    def __init__(self, intent, confidence=0.9, reasoning="테스트"):
        self.intent = intent
        self.confidence = confidence
        self.reasoning = reasoning


class FakeClassifier:
    """키워드 기반 간단한 모의 분류기"""
    def invoke(self, input_dict):
        question = input_dict.get("question", "")
        if "설치" in question or "기능" in question:
            return FakeIntentResult("document_qa")
        elif "곱하기" in question or "계산" in question:
            return FakeIntentResult("calculation")
        elif "전화" in question or "연락" in question:
            return FakeIntentResult("contact")
        return FakeIntentResult("general")


# ── Fixture ─────────────────────────────────────────────

import pytest


@pytest.fixture
def fake_classifier():
    return FakeClassifier()


@pytest.fixture
def fake_handlers():
    return {
        "document_qa": lambda q: f"문서 답변: {q}",
        "calculation": lambda q: f"계산 결과: {q}",
        "contact": lambda q: f"연락처: 02-1234-5678",
        "general": lambda q: f"일반 대화: {q}",
    }


# ── 단위 테스트 ─────────────────────────────────────────

def test_create_router는_None이_아니다(fake_classifier, fake_handlers):
    result = create_router(fake_classifier, fake_handlers)
    assert result is not None, "create_router()가 None을 반환합니다"


def test_결과는_호출_가능하다(fake_classifier, fake_handlers):
    route_fn = create_router(fake_classifier, fake_handlers)
    assert callable(route_fn), f"callable이 아닙니다: {type(route_fn)}"


def test_라우팅_결과는_딕셔너리다(fake_classifier, fake_handlers):
    route_fn = create_router(fake_classifier, fake_handlers)
    result = route_fn("설치 방법 알려줘")
    assert isinstance(result, dict), f"딕셔너리가 아닙니다: {type(result)}"


def test_결과에_필수_키가_포함된다(fake_classifier, fake_handlers):
    route_fn = create_router(fake_classifier, fake_handlers)
    result = route_fn("설치 방법 알려줘")
    required_keys = {"question", "intent", "confidence", "answer"}
    assert required_keys.issubset(result.keys()), (
        f"필수 키가 부족합니다. 필요: {required_keys}, 현재: {set(result.keys())}"
    )


def test_document_qa로_라우팅된다(fake_classifier, fake_handlers):
    route_fn = create_router(fake_classifier, fake_handlers)
    result = route_fn("설치 방법 알려줘")
    assert result["intent"] == "document_qa", f"의도가 다릅니다: {result['intent']}"


def test_calculation으로_라우팅된다(fake_classifier, fake_handlers):
    route_fn = create_router(fake_classifier, fake_handlers)
    result = route_fn("100 곱하기 12는?")
    assert result["intent"] == "calculation", f"의도가 다릅니다: {result['intent']}"


def test_contact로_라우팅된다(fake_classifier, fake_handlers):
    route_fn = create_router(fake_classifier, fake_handlers)
    result = route_fn("전화번호 알려줘")
    assert result["intent"] == "contact", f"의도가 다릅니다: {result['intent']}"


def test_general로_라우팅된다(fake_classifier, fake_handlers):
    route_fn = create_router(fake_classifier, fake_handlers)
    result = route_fn("안녕하세요!")
    assert result["intent"] == "general", f"의도가 다릅니다: {result['intent']}"
