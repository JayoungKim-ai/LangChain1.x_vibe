"""Phase 2 테스트: URL 기반 멀티모달 메시지 — HumanMessage 구조가 올바른가?"""
from ex07_multimodal import create_image_message


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_image_message는_None이_아니다(sample_url, sample_prompt):
    result = create_image_message(sample_url, sample_prompt)
    assert result is not None, "create_image_message()이 None을 반환합니다"


def test_결과는_HumanMessage다(sample_url, sample_prompt):
    from langchain_core.messages import HumanMessage

    result = create_image_message(sample_url, sample_prompt)
    assert isinstance(result, HumanMessage), f"HumanMessage 인스턴스가 아닙니다: {type(result)}"


def test_content는_리스트다(sample_url, sample_prompt):
    result = create_image_message(sample_url, sample_prompt)
    assert isinstance(result.content, list), f"content가 리스트가 아닙니다: {type(result.content)}"


def test_content에_2개_항목이_있다(sample_url, sample_prompt):
    result = create_image_message(sample_url, sample_prompt)
    assert len(result.content) == 2, f"content 항목 수가 2가 아닙니다: {len(result.content)}"


def test_첫번째_항목은_text_타입이다(sample_url, sample_prompt):
    result = create_image_message(sample_url, sample_prompt)
    first = result.content[0]
    assert first["type"] == "text", f"첫 번째 항목의 type이 'text'가 아닙니다: {first['type']}"
    assert first["text"] == sample_prompt, f"텍스트 내용이 다릅니다: {first['text']}"


def test_두번째_항목은_image_url_타입이다(sample_url, sample_prompt):
    result = create_image_message(sample_url, sample_prompt)
    second = result.content[1]
    assert second["type"] == "image_url", f"두 번째 항목의 type이 'image_url'이 아닙니다: {second['type']}"
    assert second["image_url"]["url"] == sample_url, f"이미지 URL이 다릅니다: {second['image_url']['url']}"
