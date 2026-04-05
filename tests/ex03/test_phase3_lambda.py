"""Phase 3 테스트: RunnableLambda 후처리가 올바른가?"""
from langchain_core.runnables import Runnable

from ex03_pipeline import create_lambda_processor


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_lambda_processor는_None이_아니다():
    result = create_lambda_processor()
    assert result is not None, "create_lambda_processor()가 None을 반환합니다"


def test_lambda_processor는_tuple을_반환한다():
    result = create_lambda_processor()
    assert isinstance(result, tuple), f"tuple이 아닙니다: {type(result)}"
    assert len(result) == 2, f"2개를 반환해야 합니다 (add_badge, runnable). 현재: {len(result)}"


def test_add_badge는_callable이다():
    add_badge, _ = create_lambda_processor()
    assert callable(add_badge), f"add_badge가 callable이 아닙니다: {type(add_badge)}"


def test_add_badge는_긍정에_체크를_붙인다():
    add_badge, _ = create_lambda_processor()
    result = add_badge("정상 답변입니다")
    assert result.startswith("✅"), f"✅로 시작해야 합니다: {result}"


def test_add_badge는_부정에_경고를_붙인다():
    add_badge, _ = create_lambda_processor()
    assert add_badge("확인 불가").startswith("⚠️"), "확인 불가 → ⚠️"
    assert add_badge("관련 문서 없음").startswith("⚠️"), "없 포함 → ⚠️"


def test_runnable은_Runnable이다():
    _, runnable = create_lambda_processor()
    assert isinstance(runnable, Runnable), f"Runnable이 아닙니다: {type(runnable)}"


def test_runnable_invoke는_함수와_동일하게_동작한다():
    add_badge, runnable = create_lambda_processor()
    text = "좋은 결과입니다"
    assert runnable.invoke(text) == add_badge(text), "runnable.invoke()와 add_badge()의 결과가 다릅니다"
