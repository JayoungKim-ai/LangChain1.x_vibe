"""Phase 4 테스트: RecursiveCharacterTextSplitter로 문서가 올바르게 분할되는가?"""
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ex05_rag_prep import load_documents, split_documents


# ── 단위 테스트 ──────────────────────────────────────────

def test_split_documents는_None이_아니다():
    docs = load_documents()
    result = split_documents(docs)
    assert result is not None, "split_documents()가 None을 반환합니다"


def test_split_documents는_tuple을_반환한다():
    docs = load_documents()
    result = split_documents(docs)
    assert isinstance(result, tuple), f"tuple이 아닙니다: {type(result)}"
    assert len(result) == 2, f"2개를 반환해야 합니다 (chunks, splitter). 현재: {len(result)}"


def test_chunks는_리스트이다():
    docs = load_documents()
    chunks, _ = split_documents(docs)
    assert isinstance(chunks, list), f"chunks가 list가 아닙니다: {type(chunks)}"


def test_chunks_수가_원본보다_많다():
    docs = load_documents()
    chunks, _ = split_documents(docs)
    assert len(chunks) > len(docs), \
        f"청크 수({len(chunks)})가 원본 문서 수({len(docs)})보다 많아야 합니다"


def test_모든_청크가_Document이다():
    docs = load_documents()
    chunks, _ = split_documents(docs)
    for chunk in chunks:
        assert isinstance(chunk, Document), f"Document가 아닙니다: {type(chunk)}"


def test_청크_길이가_chunk_size를_초과하지_않는다():
    docs = load_documents()
    chunks, _ = split_documents(docs, chunk_size=400)
    for chunk in chunks:
        assert len(chunk.page_content) <= 400, \
            f"청크 길이가 400자를 초과합니다: {len(chunk.page_content)}자"


def test_splitter가_올바른_타입이다():
    docs = load_documents()
    _, splitter = split_documents(docs)
    assert isinstance(splitter, RecursiveCharacterTextSplitter), \
        f"RecursiveCharacterTextSplitter가 아닙니다: {type(splitter)}"


def test_청크에_metadata_source가_보존된다():
    docs = load_documents()
    chunks, _ = split_documents(docs)
    for chunk in chunks:
        assert "source" in chunk.metadata, \
            f"청크의 metadata에 source가 없습니다: {chunk.metadata}"
