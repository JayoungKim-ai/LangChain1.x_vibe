"""Phase 2 테스트: 임베딩 모델 생성 — OpenAIEmbeddings가 올바른가?"""
from ex06_vectorstore import create_embedding_model


# ── 단위 테스트 (API 호출 없음) ──────────────────────────

def test_create_embedding_model은_None이_아니다():
    result = create_embedding_model()
    assert result is not None, "create_embedding_model()이 None을 반환합니다"


def test_임베딩_모델은_OpenAIEmbeddings_인스턴스다():
    from langchain_openai import OpenAIEmbeddings

    result = create_embedding_model()
    assert isinstance(result, OpenAIEmbeddings), f"OpenAIEmbeddings 인스턴스가 아닙니다: {type(result)}"


def test_기본_모델명은_text_embedding_3_small이다():
    result = create_embedding_model()
    assert result.model == "text-embedding-3-small", (
        f"기본 모델명이 올바르지 않습니다: {result.model}"
    )


def test_커스텀_모델명을_지정할_수_있다():
    result = create_embedding_model("text-embedding-3-large")
    assert result.model == "text-embedding-3-large", (
        f"커스텀 모델명이 적용되지 않았습니다: {result.model}"
    )


def test_embed_query_메서드가_존재한다():
    result = create_embedding_model()
    assert hasattr(result, "embed_query"), "embed_query 메서드가 없습니다"


def test_embed_documents_메서드가_존재한다():
    result = create_embedding_model()
    assert hasattr(result, "embed_documents"), "embed_documents 메서드가 없습니다"
