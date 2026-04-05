"""Phase 3 테스트: 의도 분류기 — Few-shot + with_structured_output이 올바른가?"""
from ex08_router import build_intent_classifier


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_build_intent_classifier는_None이_아니다(fake_llm):
    result = build_intent_classifier(llm=fake_llm)
    assert result is not None, "build_intent_classifier()가 None을 반환합니다"


def test_결과는_딕셔너리다(fake_llm):
    result = build_intent_classifier(llm=fake_llm)
    assert isinstance(result, dict), f"딕셔너리가 아닙니다: {type(result)}"


def test_필수_키가_포함되어_있다(fake_llm):
    result = build_intent_classifier(llm=fake_llm)
    required_keys = {"classifier", "prompt_template", "intent_schema"}
    assert required_keys.issubset(result.keys()), (
        f"필수 키가 부족합니다. 필요: {required_keys}, 현재: {set(result.keys())}"
    )


def test_prompt_template은_ChatPromptTemplate이다(fake_llm):
    from langchain_core.prompts import ChatPromptTemplate

    result = build_intent_classifier(llm=fake_llm)
    assert isinstance(result["prompt_template"], ChatPromptTemplate), (
        f"ChatPromptTemplate이 아닙니다: {type(result['prompt_template'])}"
    )


def test_프롬프트에_question_변수가_있다(fake_llm):
    result = build_intent_classifier(llm=fake_llm)
    template = result["prompt_template"]
    input_vars = template.input_variables
    assert "question" in input_vars, (
        f"question 변수가 없습니다. 현재 변수: {input_vars}"
    )


def test_intent_schema는_클래스다(fake_llm):
    result = build_intent_classifier(llm=fake_llm)
    assert isinstance(result["intent_schema"], type), (
        f"클래스가 아닙니다: {type(result['intent_schema'])}"
    )


def test_프롬프트에_카테고리_예시가_포함된다(fake_llm):
    result = build_intent_classifier(llm=fake_llm)
    template = result["prompt_template"]
    # 프롬프트 메시지 내용을 문자열로 추출
    messages = template.format_messages(question="테스트")
    system_content = messages[0].content
    # 4개 카테고리가 모두 언급되는지 확인
    for category in ["document_qa", "calculation", "contact", "general"]:
        assert category in system_content, (
            f"프롬프트에 '{category}' 카테고리가 없습니다"
        )
