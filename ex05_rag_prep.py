"""05_exercise 실습 — 문서 로딩과 RAG 준비

각 Phase의 함수를 구현하세요.
테스트: python -m pytest tests/ex05/ -v
"""

from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ── Phase 2: 샘플 문서 생성 ─────────────────────────────
def create_sample_docs(base_dir: str = "project_docs"):
    """project_docs 폴더에 3개의 샘플 문서를 생성합니다.

    조건:
      - pathlib.Path를 사용하여 base_dir 폴더 생성 (exist_ok=True)
      - 3개 파일을 UTF-8로 작성:
          1) product_manual.txt — "테크AI 스마트 어시스턴트" 포함
          2) faq.txt — "자주 묻는 질문" 포함
          3) company_info.txt — "테크AI 주식회사" 포함
      - 반환: 생성된 파일 경로 리스트 (Path 객체 3개)
    """
    docs_dir = Path(base_dir)
    docs_dir.mkdir(exist_ok=True)

    product_manual = docs_dir / "product_manual.txt"
    faq = docs_dir / "faq.txt"
    company_info = docs_dir / "company_info.txt"

    product_manual.write_text(
        """테크AI 스마트 어시스턴트 v2.0 — 제품 매뉴얼

1. 제품 개요
테크AI 스마트 어시스턴트는 사내 문서를 기반으로 질문에 답변하는 AI 서비스입니다.
RAG(Retrieval-Augmented Generation) 기술을 활용하여 정확한 정보를 제공합니다.
""".strip(),
        encoding="utf-8",
    )

    faq.write_text(
        """자주 묻는 질문 (FAQ)

Q1: API 키는 어디서 발급받나요?
A1: OpenAI 공식 웹사이트에서 계정 생성 후 발급합니다.
""".strip(),
        encoding="utf-8",
    )

    company_info.write_text(
        """테크AI 주식회사 — 회사 소개

설립: 2024년 3월
본사: 서울특별시 강남구 테헤란로 123
고객센터: 02-1234-5678
""".strip(),
        encoding="utf-8",
    )

    return [product_manual, faq, company_info]


# ── Phase 3: 문서 로딩 ──────────────────────────────────
def load_documents(docs_dir: str = "project_docs"):
    """DirectoryLoader로 폴더 내 .txt 파일을 모두 로드합니다.

    조건:
      - DirectoryLoader 사용 (langchain_community.document_loaders)
      - glob=\"**/*.txt\"
      - loader_cls=TextLoader, loader_kwargs={\"encoding\": \"utf-8\"}
      - loader.load() 호출
      - 반환: Document 객체 리스트
    """
    loader = DirectoryLoader(
        docs_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    return loader.load()


# ── Phase 4: 텍스트 분할 ────────────────────────────────
def split_documents(documents, chunk_size: int = 400, chunk_overlap: int = 80):
    """RecursiveCharacterTextSplitter로 문서를 청크로 분할합니다.

    조건:
      - RecursiveCharacterTextSplitter 사용 (langchain_text_splitters)
      - chunk_size, chunk_overlap 파라미터 적용
      - splitter.split_documents(documents) 호출
      - 반환: (chunks, splitter) 튜플
          - chunks: 분할된 Document 리스트
          - splitter: RecursiveCharacterTextSplitter 인스턴스
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    return chunks, splitter


# ── Phase 5: chunk_size 실험 ─────────────────────────────
def experiment_chunk_sizes(documents, sizes=None):
    """다양한 chunk_size로 분할 결과를 비교합니다.

    조건:
      - sizes가 None이면 기본값 [200, 400, 800] 사용
      - 각 size에 대해:
          - overlap = int(size * 0.2)
          - RecursiveCharacterTextSplitter로 분할
      - 반환: list[dict] 형태:
          [
              {
                  \"chunk_size\": int,
                  \"chunk_overlap\": int,
                  \"num_chunks\": int,
                  \"avg_length\": float,    — 청크당 평균 문자 수
              },
              ...
          ]
    """
    if sizes is None:
        sizes = [200, 400, 800]

    results = []
    for size in sizes:
        overlap = int(size * 0.2)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
        )
        chunks = splitter.split_documents(documents)
        avg_length = (
            sum(len(chunk.page_content) for chunk in chunks) / len(chunks)
            if chunks
            else 0.0
        )

        results.append(
            {
                "chunk_size": size,
                "chunk_overlap": overlap,
                "num_chunks": len(chunks),
                "avg_length": avg_length,
            }
        )

    return results


# ── Phase 6: PDF 문서 로딩 ───────────────────────────────
def load_pdf_pages(pdf_path: str):
    """PyPDFLoader로 PDF 파일을 페이지별로 로드합니다.

    조건:
      - PyPDFLoader 사용 (langchain_community.document_loaders)
      - loader.load() 호출
      - 반환: dict 형태:
          {
              \"pages\": list[Document],    — 페이지별 Document 리스트
              \"num_pages\": int,           — 전체 페이지 수
              \"first_page_preview\": str,  — 첫 페이지 content[:200]
          }
    """
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    first_page_preview = pages[0].page_content[:200] if pages else ""

    return {
        "pages": pages,
        "num_pages": len(pages),
        "first_page_preview": first_page_preview,
    }
