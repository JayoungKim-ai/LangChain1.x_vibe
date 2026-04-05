"""tests/ex06 공통 설정 — 환경변수 로드 및 경로 설정"""
import sys
from pathlib import Path

import pytest
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings

# 프로젝트 루트를 Python 경로에 추가
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


@pytest.fixture(scope="session", autouse=True)
def setup_env():
    """모든 테스트 실행 전에 .env를 로드합니다."""
    load_dotenv()


# ── FakeEmbeddings: API 없이 테스트하기 위한 임베딩 ──────────

class FakeEmbeddings(Embeddings):
    """API 호출 없이 결정적 임베딩을 생성하는 테스트용 클래스"""

    def __init__(self, size: int = 1536):
        self.size = size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        import hashlib
        import random

        h = int(hashlib.md5(text.encode()).hexdigest(), 16)
        rng = random.Random(h % (2**32))
        return [rng.random() for _ in range(self.size)]


# ── 공통 Fixture ────────────────────────────────────────

@pytest.fixture
def fake_embeddings():
    """API 없이 동작하는 FakeEmbeddings 인스턴스"""
    return FakeEmbeddings(size=1536)


@pytest.fixture
def sample_documents():
    """테스트용 샘플 Document 리스트"""
    from langchain_core.documents import Document

    return [
        Document(
            page_content="LangChain은 AI 애플리케이션 개발 프레임워크입니다.",
            metadata={"source": "doc1.txt"},
        ),
        Document(
            page_content="FAISS는 Facebook이 만든 벡터 검색 라이브러리입니다.",
            metadata={"source": "doc2.txt"},
        ),
        Document(
            page_content="임베딩은 텍스트를 고차원 벡터로 변환하는 기술입니다.",
            metadata={"source": "doc3.txt"},
        ),
        Document(
            page_content="RAG는 검색 증강 생성으로 외부 문서를 참고하여 답변합니다.",
            metadata={"source": "doc1.txt"},
        ),
        Document(
            page_content="코사인 유사도는 두 벡터 간의 각도로 유사성을 측정합니다.",
            metadata={"source": "doc2.txt"},
        ),
    ]


@pytest.fixture
def sample_texts():
    """코사인 유사도 비교용 샘플 텍스트"""
    return [
        "LangChain은 AI 프레임워크",
        "LangChain의 역할과 기능",
        "오늘 서울 날씨가 좋습니다",
    ]


@pytest.fixture
def vector_store_with_docs(sample_documents, fake_embeddings):
    """FakeEmbeddings로 생성된 FAISS 벡터 스토어"""
    from langchain_community.vectorstores import FAISS

    return FAISS.from_documents(sample_documents, fake_embeddings)
