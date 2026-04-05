"""Phase 5 테스트: 분석 프롬프트 조합 — SystemMessage + HumanMessage 구조가 올바른가?"""
from ex07_multimodal import create_analysis_messages


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_analysis_messages는_None이_아니다(sample_base64, sample_prompt, sample_system_prompt):
    result = create_analysis_messages(sample_base64, sample_prompt, sample_system_prompt)
    assert result is not None, "create_analysis_messages()가 None을 반환합니다"


def test_결과는_리스트다(sample_base64, sample_prompt, sample_system_prompt):
    result = create_analysis_messages(sample_base64, sample_prompt, sample_system_prompt)
    assert isinstance(result, list), f"리스트가 아닙니다: {type(result)}"


def test_결과에_2개_메시지가_있다(sample_base64, sample_prompt, sample_system_prompt):
    result = create_analysis_messages(sample_base64, sample_prompt, sample_system_prompt)
    assert len(result) == 2, f"메시지가 2개가 아닙니다: {len(result)}"


def test_첫번째는_SystemMessage다(sample_base64, sample_prompt, sample_system_prompt):
    from langchain_core.messages import SystemMessage

    result = create_analysis_messages(sample_base64, sample_prompt, sample_system_prompt)
    assert isinstance(result[0], SystemMessage), (
        f"첫 번째 메시지가 SystemMessage가 아닙니다: {type(result[0])}"
    )


def test_두번째는_HumanMessage다(sample_base64, sample_prompt, sample_system_prompt):
    from langchain_core.messages import HumanMessage

    result = create_analysis_messages(sample_base64, sample_prompt, sample_system_prompt)
    assert isinstance(result[1], HumanMessage), (
        f"두 번째 메시지가 HumanMessage가 아닙니다: {type(result[1])}"
    )


def test_시스템_메시지에_분석_지침이_포함된다(sample_base64, sample_prompt, sample_system_prompt):
    result = create_analysis_messages(sample_base64, sample_prompt, sample_system_prompt)
    system_content = result[0].content
    assert "분석" in system_content or "전문가" in system_content, (
        f"시스템 메시지에 분석 관련 내용이 없습니다: {system_content[:100]}"
    )


def test_휴먼_메시지에_이미지가_포함된다(sample_base64, sample_prompt, sample_system_prompt):
    result = create_analysis_messages(sample_base64, sample_prompt, sample_system_prompt)
    human_content = result[1].content
    assert isinstance(human_content, list), "HumanMessage content가 리스트가 아닙니다"
    image_blocks = [b for b in human_content if b.get("type") == "image_url"]
    assert len(image_blocks) > 0, "이미지 블록이 없습니다"


def test_휴먼_메시지에_프롬프트가_포함된다(sample_base64, sample_prompt, sample_system_prompt):
    result = create_analysis_messages(sample_base64, sample_prompt, sample_system_prompt)
    human_content = result[1].content
    text_blocks = [b for b in human_content if b.get("type") == "text"]
    assert len(text_blocks) > 0, "텍스트 블록이 없습니다"
    assert text_blocks[0]["text"] == sample_prompt, (
        f"프롬프트 내용이 다릅니다: {text_blocks[0]['text']}"
    )
