"""Phase 5 테스트: Retriever 검색 — 벡터 스토어에서 검색이 올바른가?"""
from langchain_core.documents import Document

from ex06_vectorstore import search_with_retriever


# ── 단위 테스트 (FakeEmbeddings 사용, API 호출 없음) ──────

def test_search_with_retriever는_None이_아니다(vector_store_with_docs):
    result = search_with_retriever(vector_store_with_docs, "AI 프레임워크")
    assert result is not None, "search_with_retriever()가 None을 반환합니다"


def test_결과는_딕셔너리다(vector_store_with_docs):
    result = search_with_retriever(vector_store_with_docs, "AI 프레임워크")
    assert isinstance(result, dict), f"딕셔너리가 아닙니다: {type(result)}"


def test_필수_키가_포함되어_있다(vector_store_with_docs):
    result = search_with_retriever(vector_store_with_docs, "AI 프레임워크")
    assert "retriever" in result, "'retriever' 키가 없습니다"
    assert "results" in result, "'results' 키가 없습니다"
    assert "num_results" in result, "'num_results' 키가 없습니다"
    assert "sources" in result, "'sources' 키가 없습니다"


def test_results는_리스트다(vector_store_with_docs):
    result = search_with_retriever(vector_store_with_docs, "AI 프레임워크")
    assert isinstance(result["results"], list), (
        f"results가 리스트가 아닙니다: {type(result['results'])}"
    )


def test_results의_각_항목은_Document다(vector_store_with_docs):
    result = search_with_retriever(vector_store_with_docs, "AI 프레임워크")
    for doc in result["results"]:
        assert isinstance(doc, Document), f"Document가 아닙니다: {type(doc)}"


def test_기본_k는_3이다(vector_store_with_docs):
    result = search_with_retriever(vector_store_with_docs, "AI 프레임워크")
    assert result["num_results"] <= 3, (
        f"기본 k=3인데 결과가 {result['num_results']}개입니다"
    )


def test_k값을_변경할_수_있다(vector_store_with_docs):
    result = search_with_retriever(vector_store_with_docs, "AI 프레임워크", k=2)
    assert result["num_results"] <= 2, (
        f"k=2인데 결과가 {result['num_results']}개입니다"
    )


def test_sources는_문자열_리스트다(vector_store_with_docs):
    result = search_with_retriever(vector_store_with_docs, "AI 프레임워크")
    assert isinstance(result["sources"], list), (
        f"sources가 리스트가 아닙니다: {type(result['sources'])}"
    )
    for source in result["sources"]:
        assert isinstance(source, str), f"source가 문자열이 아닙니다: {type(source)}"
