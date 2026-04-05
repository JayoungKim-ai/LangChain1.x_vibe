"""Phase 4 테스트: FAISS 벡터 스토어 — 벡터 스토어가 올바르게 생성되는가?"""
from pathlib import Path

from ex06_vectorstore import create_vector_store


# ── 단위 테스트 (FakeEmbeddings 사용, API 호출 없음) ──────

def test_create_vector_store는_None이_아니다(sample_documents, fake_embeddings):
    result = create_vector_store(sample_documents, fake_embeddings)
    assert result is not None, "create_vector_store()가 None을 반환합니다"


def test_결과는_딕셔너리다(sample_documents, fake_embeddings):
    result = create_vector_store(sample_documents, fake_embeddings)
    assert isinstance(result, dict), f"딕셔너리가 아닙니다: {type(result)}"


def test_필수_키가_포함되어_있다(sample_documents, fake_embeddings):
    result = create_vector_store(sample_documents, fake_embeddings)
    assert "vector_store" in result, "'vector_store' 키가 없습니다"
    assert "num_documents" in result, "'num_documents' 키가 없습니다"
    assert "saved" in result, "'saved' 키가 없습니다"


def test_vector_store는_FAISS_인스턴스다(sample_documents, fake_embeddings):
    from langchain_community.vectorstores import FAISS

    result = create_vector_store(sample_documents, fake_embeddings)
    assert isinstance(result["vector_store"], FAISS), (
        f"FAISS 인스턴스가 아닙니다: {type(result['vector_store'])}"
    )


def test_문서_수가_일치한다(sample_documents, fake_embeddings):
    result = create_vector_store(sample_documents, fake_embeddings)
    assert result["num_documents"] == len(sample_documents), (
        f"문서 수 불일치: 기대 {len(sample_documents)}, 실제 {result['num_documents']}"
    )


def test_저장_없이_생성하면_saved는_False다(sample_documents, fake_embeddings):
    result = create_vector_store(sample_documents, fake_embeddings)
    assert result["saved"] is False, "save_path 없이 생성했는데 saved가 True입니다"


def test_저장_경로를_지정하면_saved는_True다(sample_documents, fake_embeddings, tmp_path):
    save_path = str(tmp_path / "test_store")
    result = create_vector_store(sample_documents, fake_embeddings, save_path=save_path)
    assert result["saved"] is True, "save_path를 지정했는데 saved가 False입니다"


def test_저장된_디렉토리가_존재한다(sample_documents, fake_embeddings, tmp_path):
    save_path = str(tmp_path / "test_store")
    create_vector_store(sample_documents, fake_embeddings, save_path=save_path)
    assert Path(save_path).exists(), f"저장 디렉토리가 존재하지 않습니다: {save_path}"
