"""Phase 4 테스트: 중첩 모델 — KeyPoint와 ArticleSummary가 올바른가?"""
from pydantic import BaseModel

from ex02_structured import create_article_models


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_article_models은_None이_아니다():
    result = create_article_models()
    assert result is not None, "create_article_models()가 None을 반환합니다"


def test_create_article_models은_튜플을_반환한다():
    result = create_article_models()
    assert isinstance(result, tuple), f"tuple이 아닙니다: {type(result)}"
    assert len(result) == 2, f"2개의 모델을 반환해야 합니다 (현재: {len(result)}개)"


def test_KeyPoint는_BaseModel_서브클래스다():
    KeyPoint, _ = create_article_models()
    assert issubclass(KeyPoint, BaseModel), "KeyPoint가 BaseModel 서브클래스가 아닙니다"


def test_ArticleSummary는_BaseModel_서브클래스다():
    _, ArticleSummary = create_article_models()
    assert issubclass(ArticleSummary, BaseModel), "ArticleSummary가 BaseModel 서브클래스가 아닙니다"


def test_KeyPoint에_title과_detail_필드가_있다():
    KeyPoint, _ = create_article_models()
    fields = list(KeyPoint.model_fields)
    assert "title" in fields, f"'title' 필드 없음. 현재: {fields}"
    assert "detail" in fields, f"'detail' 필드 없음. 현재: {fields}"


def test_ArticleSummary에_필수_필드가_있다():
    _, ArticleSummary = create_article_models()
    fields = list(ArticleSummary.model_fields)
    for field in ["headline", "key_points", "category", "importance"]:
        assert field in fields, f"'{field}' 필드 없음. 현재: {fields}"


def test_key_points는_KeyPoint_리스트를_받는다():
    KeyPoint, ArticleSummary = create_article_models()
    kp1 = KeyPoint(title="포인트1", detail="설명1")
    kp2 = KeyPoint(title="포인트2", detail="설명2")
    summary = ArticleSummary(
        headline="테스트",
        key_points=[kp1, kp2],
        category="기술",
        importance=3,
    )
    assert len(summary.key_points) == 2
    assert summary.key_points[0].title == "포인트1"
    assert summary.key_points[1].detail == "설명2"


def test_ArticleSummary_인스턴스를_생성할_수_있다():
    KeyPoint, ArticleSummary = create_article_models()
    kp = KeyPoint(title="테스트 포인트", detail="상세 설명입니다")
    summary = ArticleSummary(
        headline="테스트 기사",
        key_points=[kp],
        category="기술",
        importance=4,
    )
    assert summary.headline == "테스트 기사"
    assert summary.category == "기술"
    assert summary.importance == 4
