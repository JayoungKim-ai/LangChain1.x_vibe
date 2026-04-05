"""Phase 6 테스트: 구조화 비전 체인 — Pydantic + with_structured_output이 올바른가?"""
from ex07_multimodal import build_structured_vision


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_build_structured_vision은_None이_아니다():
    result = build_structured_vision()
    assert result is not None, "build_structured_vision()이 None을 반환합니다"


def test_결과는_딕셔너리다():
    result = build_structured_vision()
    assert isinstance(result, dict), f"딕셔너리가 아닙니다: {type(result)}"


def test_필수_키가_포함되어_있다():
    result = build_structured_vision()
    required_keys = {"structured_llm", "model_class"}
    assert required_keys.issubset(result.keys()), (
        f"필수 키가 부족합니다. 필요: {required_keys}, 현재: {set(result.keys())}"
    )


def test_model_class에_필수_필드가_있다():
    result = build_structured_vision()
    model_cls = result["model_class"]
    fields = set(model_cls.model_fields.keys())
    required_fields = {"objects", "dominant_color", "mood"}
    assert required_fields.issubset(fields), (
        f"필수 필드가 부족합니다. 필요: {required_fields}, 현재: {fields}"
    )


def test_model_class_인스턴스를_생성할_수_있다():
    result = build_structured_vision()
    model_cls = result["model_class"]
    instance = model_cls(
        objects=["빨간 사각형"],
        dominant_color="빨강",
        mood="강렬한",
    )
    assert instance.objects == ["빨간 사각형"]
    assert instance.dominant_color == "빨강"
    assert instance.mood == "강렬한"


def test_structured_llm은_Runnable이다():
    from langchain_core.runnables import Runnable

    result = build_structured_vision()
    assert isinstance(result["structured_llm"], Runnable), (
        f"Runnable 인스턴스가 아닙니다: {type(result['structured_llm'])}"
    )
