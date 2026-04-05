"""Phase 2 테스트: Pydantic 모델 — 감정 분석 스키마가 올바른가?"""
from pydantic import BaseModel

from ex02_structured import create_sentiment_model


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_sentiment_model은_None이_아니다():
    Model = create_sentiment_model()
    assert Model is not None, "create_sentiment_model()이 None을 반환합니다"


def test_sentiment는_BaseModel_서브클래스다():
    Model = create_sentiment_model()
    assert issubclass(Model, BaseModel), f"BaseModel 서브클래스가 아닙니다: {Model}"


def test_sentiment에_label_필드가_있다():
    Model = create_sentiment_model()
    assert "label" in Model.model_fields, f"'label' 필드 없음. 현재: {list(Model.model_fields)}"


def test_sentiment에_score_필드가_있다():
    Model = create_sentiment_model()
    assert "score" in Model.model_fields, f"'score' 필드 없음. 현재: {list(Model.model_fields)}"


def test_sentiment에_reason_필드가_있다():
    Model = create_sentiment_model()
    assert "reason" in Model.model_fields, f"'reason' 필드 없음. 현재: {list(Model.model_fields)}"


def test_sentiment_인스턴스를_생성할_수_있다():
    Model = create_sentiment_model()
    obj = Model(label="긍정", score=0.9, reason="좋은 표현")
    assert obj.label == "긍정"
    assert obj.score == 0.9
    assert obj.reason == "좋은 표현"
