"""Phase 4 테스트: Base64 이미지 메시지 — data:image/png;base64 형식이 올바른가?"""
from ex07_multimodal import create_base64_image_message


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_base64_image_message는_None이_아니다(sample_base64, sample_prompt):
    result = create_base64_image_message(sample_base64, sample_prompt)
    assert result is not None, "create_base64_image_message()가 None을 반환합니다"


def test_결과는_HumanMessage다(sample_base64, sample_prompt):
    from langchain_core.messages import HumanMessage

    result = create_base64_image_message(sample_base64, sample_prompt)
    assert isinstance(result, HumanMessage), f"HumanMessage 인스턴스가 아닙니다: {type(result)}"


def test_content는_리스트다(sample_base64, sample_prompt):
    result = create_base64_image_message(sample_base64, sample_prompt)
    assert isinstance(result.content, list), f"content가 리스트가 아닙니다: {type(result.content)}"


def test_content에_2개_항목이_있다(sample_base64, sample_prompt):
    result = create_base64_image_message(sample_base64, sample_prompt)
    assert len(result.content) == 2, f"content 항목 수가 2가 아닙니다: {len(result.content)}"


def test_이미지_URL에_base64_접두사가_포함된다(sample_base64, sample_prompt):
    result = create_base64_image_message(sample_base64, sample_prompt)
    image_block = result.content[1]
    url = image_block["image_url"]["url"]
    assert url.startswith("data:image/png;base64,"), (
        f"Base64 접두사가 없습니다: {url[:50]}..."
    )


def test_텍스트_블록에_프롬프트가_포함된다(sample_base64, sample_prompt):
    result = create_base64_image_message(sample_base64, sample_prompt)
    text_block = result.content[0]
    assert text_block["type"] == "text", f"type이 'text'가 아닙니다: {text_block['type']}"
    assert text_block["text"] == sample_prompt, f"프롬프트 내용이 다릅니다: {text_block['text']}"
