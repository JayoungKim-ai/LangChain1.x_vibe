"""Phase 6 테스트: 향상된 파이프라인 — 전처리/후처리가 동작하는가?"""
from langchain_core.runnables import Runnable

from ex03_pipeline import create_enhanced_pipeline


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_enhanced_pipeline은_None이_아니다():
    result = create_enhanced_pipeline()
    assert result is not None, "create_enhanced_pipeline()이 None을 반환합니다"


def test_enhanced_pipeline은_tuple을_반환한다():
    result = create_enhanced_pipeline()
    assert isinstance(result, tuple), f"tuple이 아닙니다: {type(result)}"
    assert len(result) == 3, f"3개를 반환해야 합니다 (preprocess, postprocess, pipeline). 현재: {len(result)}"


def test_preprocess는_callable이다():
    preprocess, _, _ = create_enhanced_pipeline()
    assert callable(preprocess), f"preprocess가 callable이 아닙니다: {type(preprocess)}"


def test_preprocess는_공백을_제거한다():
    preprocess, _, _ = create_enhanced_pipeline()
    result = preprocess("  설치 방법  ")
    assert result.startswith("설치"), f"앞 공백이 제거되지 않았습니다: '{result}'"
    assert not result.endswith(" "), f"뒤 공백이 제거되지 않았습니다: '{result}'"


def test_preprocess는_물음표를_추가한다():
    preprocess, _, _ = create_enhanced_pipeline()
    result = preprocess("설치 방법")
    assert result.endswith("?"), f"물음표가 추가되지 않았습니다: '{result}'"
    # 이미 물음표가 있으면 추가하지 않음
    result2 = preprocess("설치 방법?")
    assert not result2.endswith("??"), f"물음표가 중복 추가되었습니다: '{result2}'"


def test_postprocess는_callable이다():
    _, postprocess, _ = create_enhanced_pipeline()
    assert callable(postprocess), f"postprocess가 callable이 아닙니다: {type(postprocess)}"


def test_postprocess는_뱃지를_붙인다():
    _, postprocess, _ = create_enhanced_pipeline()
    assert postprocess("정상 답변").startswith("✅"), "정상 → ✅"
    assert postprocess("확인 불가").startswith("⚠️"), "확인 불가 → ⚠️"
    assert postprocess("관련 문서 없음").startswith("⚠️"), "없음 → ⚠️"


def test_pipeline은_Runnable이다():
    _, _, pipeline = create_enhanced_pipeline()
    assert isinstance(pipeline, Runnable), f"Runnable이 아닙니다: {type(pipeline)}"


# ── 통합 테스트 (API 호출) ───────────────────────────────

def test_pipeline은_문자열을_반환한다():
    _, _, pipeline = create_enhanced_pipeline()
    result = pipeline.invoke("설치 방법")
    assert isinstance(result, str), f"str이 아닙니다: {type(result)}"
    assert result.startswith("✅") or result.startswith("⚠️"), f"뱃지가 없습니다: {result}"
