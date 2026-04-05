"""Phase 6 테스트: RAG 체인 구성 — Retriever + LLM 파이프라인이 올바른가?"""
from ex06_vectorstore import build_rag_chain


# ── 단위 테스트 (체인 구조 검증, API 호출 없음) ───────────

def test_build_rag_chain은_None이_아니다(vector_store_with_docs):
    retriever = vector_store_with_docs.as_retriever()
    result = build_rag_chain(retriever)
    assert result is not None, "build_rag_chain()이 None을 반환합니다"


def test_결과는_딕셔너리다(vector_store_with_docs):
    retriever = vector_store_with_docs.as_retriever()
    result = build_rag_chain(retriever)
    assert isinstance(result, dict), f"딕셔너리가 아닙니다: {type(result)}"


def test_필수_키가_포함되어_있다(vector_store_with_docs):
    retriever = vector_store_with_docs.as_retriever()
    result = build_rag_chain(retriever)
    assert "chain" in result, "'chain' 키가 없습니다"
    assert "prompt_template" in result, "'prompt_template' 키가 없습니다"


def test_chain은_Runnable이다(vector_store_with_docs):
    from langchain_core.runnables import Runnable

    retriever = vector_store_with_docs.as_retriever()
    result = build_rag_chain(retriever)
    assert isinstance(result["chain"], Runnable), (
        f"Runnable이 아닙니다: {type(result['chain'])}"
    )


def test_프롬프트에_context_변수가_있다(vector_store_with_docs):
    retriever = vector_store_with_docs.as_retriever()
    result = build_rag_chain(retriever)
    input_vars = result["prompt_template"].input_variables
    assert "context" in input_vars, (
        f"프롬프트에 'context' 변수가 없습니다. 현재: {input_vars}"
    )


def test_프롬프트에_question_변수가_있다(vector_store_with_docs):
    retriever = vector_store_with_docs.as_retriever()
    result = build_rag_chain(retriever)
    input_vars = result["prompt_template"].input_variables
    assert "question" in input_vars, (
        f"프롬프트에 'question' 변수가 없습니다. 현재: {input_vars}"
    )
