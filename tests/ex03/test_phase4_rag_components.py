"""Phase 4 테스트: RAG 구성 요소 — fake_retriever와 rag_prompt가 올바른가?"""
from langchain_core.prompts import ChatPromptTemplate

from ex03_pipeline import create_rag_components


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_rag_components는_None이_아니다():
    result = create_rag_components()
    assert result is not None, "create_rag_components()가 None을 반환합니다"


def test_rag_components는_tuple을_반환한다():
    result = create_rag_components()
    assert isinstance(result, tuple), f"tuple이 아닙니다: {type(result)}"
    assert len(result) == 2, f"2개를 반환해야 합니다 (fake_retriever, rag_prompt). 현재: {len(result)}"


def test_fake_retriever는_callable이다():
    fake_retriever, _ = create_rag_components()
    assert callable(fake_retriever), f"fake_retriever가 callable이 아닙니다: {type(fake_retriever)}"


def test_fake_retriever는_설치를_검색한다():
    fake_retriever, _ = create_rag_components()
    result = fake_retriever("설치 방법 알려줘")
    assert "설치" in result or "Python" in result, f"설치 관련 문서를 반환해야 합니다: {result}"
    assert result != "관련 문서 없음", "설치 키워드가 있으므로 문서를 찾아야 합니다"


def test_fake_retriever는_가격을_검색한다():
    fake_retriever, _ = create_rag_components()
    result = fake_retriever("가격이 얼마야?")
    assert "가격" in result or "플랜" in result or "$" in result, f"가격 관련 문서를 반환해야 합니다: {result}"
    assert result != "관련 문서 없음", "가격 키워드가 있으므로 문서를 찾아야 합니다"


def test_fake_retriever는_미매칭시_기본_응답을_반환한다():
    fake_retriever, _ = create_rag_components()
    result = fake_retriever("환불 정책은?")
    assert result == "관련 문서 없음", f"매칭 실패 시 '관련 문서 없음' 반환해야 합니다: {result}"


def test_rag_prompt는_ChatPromptTemplate이다():
    _, rag_prompt = create_rag_components()
    assert isinstance(rag_prompt, ChatPromptTemplate), f"ChatPromptTemplate이 아닙니다: {type(rag_prompt)}"


def test_rag_prompt에_context와_question_변수가_있다():
    _, rag_prompt = create_rag_components()
    variables = rag_prompt.input_variables
    assert "context" in variables, f"'context' 변수 없음. 현재: {variables}"
    assert "question" in variables, f"'question' 변수 없음. 현재: {variables}"
