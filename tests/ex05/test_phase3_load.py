"""Phase 3 테스트: DirectoryLoader로 문서가 올바르게 로드되는가?"""
from langchain_core.documents import Document

from ex05_rag_prep import load_documents


# ── 단위 테스트 (project_docs 폴더가 이미 존재해야 함) ───

def test_load_documents는_None이_아니다():
    result = load_documents()
    assert result is not None, "load_documents()가 None을 반환합니다"


def test_load_documents는_리스트를_반환한다():
    result = load_documents()
    assert isinstance(result, list), f"list가 아닙니다: {type(result)}"


def test_3개_문서를_로드한다():
    result = load_documents()
    assert len(result) == 3, f"3개의 문서를 로드해야 합니다. 현재: {len(result)}"


def test_모든_항목이_Document이다():
    result = load_documents()
    for doc in result:
        assert isinstance(doc, Document), f"Document가 아닙니다: {type(doc)}"


def test_Document에는_page_content가_있다():
    result = load_documents()
    for doc in result:
        assert hasattr(doc, "page_content"), "page_content 속성이 없습니다"
        assert len(doc.page_content) > 0, "page_content가 비어있습니다"


def test_Document에는_metadata_source가_있다():
    result = load_documents()
    for doc in result:
        assert "source" in doc.metadata, f"metadata에 source가 없습니다: {doc.metadata}"
