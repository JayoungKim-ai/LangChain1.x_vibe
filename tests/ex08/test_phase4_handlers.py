"""Phase 4 테스트: 핸들러 체인 — 4개 핸들러가 올바르게 정의되었는가?"""
from ex08_router import create_handler_chains


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_handler_chains는_None이_아니다(fake_llm):
    result = create_handler_chains(llm=fake_llm)
    assert result is not None, "create_handler_chains()가 None을 반환합니다"


def test_결과는_딕셔너리다(fake_llm):
    result = create_handler_chains(llm=fake_llm)
    assert isinstance(result, dict), f"딕셔너리가 아닙니다: {type(result)}"


def test_필수_키가_포함되어_있다(fake_llm):
    result = create_handler_chains(llm=fake_llm)
    required_keys = {"handlers", "contact_info"}
    assert required_keys.issubset(result.keys()), (
        f"필수 키가 부족합니다. 필요: {required_keys}, 현재: {set(result.keys())}"
    )


def test_4개_핸들러가_모두_있다(fake_llm):
    result = create_handler_chains(llm=fake_llm)
    handlers = result["handlers"]
    required_handlers = {"document_qa", "calculation", "contact", "general"}
    assert required_handlers.issubset(handlers.keys()), (
        f"핸들러가 부족합니다. 필요: {required_handlers}, 현재: {set(handlers.keys())}"
    )


def test_각_핸들러는_호출_가능하다(fake_llm):
    result = create_handler_chains(llm=fake_llm)
    handlers = result["handlers"]
    for name, handler in handlers.items():
        assert callable(handler), f"{name} 핸들러가 callable이 아닙니다: {type(handler)}"


def test_contact_info에_필수_항목이_있다(fake_llm):
    result = create_handler_chains(llm=fake_llm)
    contact_info = result["contact_info"]
    required_items = {"phone", "email", "hours"}
    assert required_items.issubset(contact_info.keys()), (
        f"연락처 항목이 부족합니다. 필요: {required_items}, 현재: {set(contact_info.keys())}"
    )


def test_contact_핸들러는_연락처_정보를_반환한다(fake_llm):
    result = create_handler_chains(llm=fake_llm)
    handlers = result["handlers"]
    answer = handlers["contact"]("전화번호 알려줘")
    assert isinstance(answer, str), f"문자열이 아닙니다: {type(answer)}"
    assert len(answer) > 0, "빈 문자열입니다"
    # 연락처 정보가 포함되어야 함
    assert "02-1234-5678" in answer or "support@" in answer or "연락" in answer, (
        f"연락처 정보가 포함되지 않았습니다: {answer[:100]}"
    )


def test_contact_핸들러에_전화번호가_포함된다(fake_llm):
    result = create_handler_chains(llm=fake_llm)
    handlers = result["handlers"]
    answer = handlers["contact"]("전화번호")
    assert "02-1234-5678" in answer, f"전화번호가 없습니다: {answer}"
