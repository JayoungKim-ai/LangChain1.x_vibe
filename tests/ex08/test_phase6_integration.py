"""Phase 6 테스트: 전체 통합 빌더 — build_router_agent가 올바르게 조립되는가?"""
from ex08_router import build_router_agent


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_build_router_agent는_None이_아니다(fake_llm):
    result = build_router_agent(llm=fake_llm)
    assert result is not None, "build_router_agent()가 None을 반환합니다"


def test_결과는_딕셔너리다(fake_llm):
    result = build_router_agent(llm=fake_llm)
    assert isinstance(result, dict), f"딕셔너리가 아닙니다: {type(result)}"


def test_필수_키가_포함되어_있다(fake_llm):
    result = build_router_agent(llm=fake_llm)
    required_keys = {"route_question", "classifier", "handlers", "intent_schema"}
    assert required_keys.issubset(result.keys()), (
        f"필수 키가 부족합니다. 필요: {required_keys}, 현재: {set(result.keys())}"
    )


def test_route_question은_호출_가능하다(fake_llm):
    result = build_router_agent(llm=fake_llm)
    assert callable(result["route_question"]), (
        f"route_question이 callable이 아닙니다: {type(result['route_question'])}"
    )


def test_handlers에_4개_핸들러가_있다(fake_llm):
    result = build_router_agent(llm=fake_llm)
    handlers = result["handlers"]
    required_handlers = {"document_qa", "calculation", "contact", "general"}
    assert required_handlers.issubset(handlers.keys()), (
        f"핸들러가 부족합니다. 필요: {required_handlers}, 현재: {set(handlers.keys())}"
    )


def test_intent_schema는_BaseModel을_상속한다(fake_llm):
    from pydantic import BaseModel

    result = build_router_agent(llm=fake_llm)
    assert issubclass(result["intent_schema"], BaseModel), (
        f"BaseModel을 상속하지 않습니다: {result['intent_schema']}"
    )
