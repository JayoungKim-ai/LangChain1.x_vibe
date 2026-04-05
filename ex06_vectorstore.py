"""06_exercise 실습 — 임베딩, 벡터 스토어, 검색기

각 Phase의 함수를 구현하세요.
테스트: python -m pytest tests/ex06/ -v
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


# ── Phase 2: 임베딩 모델 생성 ─────────────────────────────
def create_embedding_model(model_name: str = "text-embedding-3-small"):
    """OpenAIEmbeddings 임베딩 모델을 생성합니다.

    조건:
      - OpenAIEmbeddings 사용 (langchain_openai)
      - model 파라미터에 model_name 전달
      - 반환: OpenAIEmbeddings 인스턴스
    """
    return OpenAIEmbeddings(model=model_name)


# ── Phase 3: 코사인 유사도 비교 ─────────────────────────────
def embed_and_compare(embeddings, texts: list[str]):
    """여러 텍스트를 임베딩하고 모든 쌍의 코사인 유사도를 비교합니다.

    조건:
      - embeddings.embed_documents(texts) 로 벡터 생성
      - numpy를 사용하여 코사인 유사도 계산
      - 모든 (i, j) 쌍 비교 (i < j)
      - 반환: list[dict] 형태:
          [
              {
                  \"text_a\": str,       — 첫 번째 텍스트
                  \"text_b\": str,       — 두 번째 텍스트
                  \"similarity\": float, — 코사인 유사도 (-1 ~ 1)
              },
              ...
          ]
    """
    vectors = embeddings.embed_documents(texts)
    comparisons = []

    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a = np.array(vectors[i])
            b = np.array(vectors[j])
            similarity = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            comparisons.append(
                {
                    "text_a": texts[i],
                    "text_b": texts[j],
                    "similarity": similarity,
                }
            )

    return comparisons


# ── Phase 4: FAISS 벡터 스토어 생성 ─────────────────────────
def create_vector_store(documents, embeddings, save_path: str | None = None):
    """FAISS 벡터 스토어를 생성하고 선택적으로 저장합니다.

    조건:
      - FAISS.from_documents(documents, embeddings) 사용
      - save_path가 주어지면 vector_store.save_local(save_path) 호출
      - 반환: dict 형태:
          {
              \"vector_store\": FAISS,   — 벡터 스토어 인스턴스
              \"num_documents\": int,    — 저장된 문서 수
              \"saved\": bool,           — 저장 여부
          }
    """
    vector_store = FAISS.from_documents(documents, embeddings)
    saved = False

    if save_path:
        target_path = Path(save_path)
        target_path.mkdir(parents=True, exist_ok=True)

        try:
            vector_store.save_local(str(target_path))
        except RuntimeError:
            with tempfile.TemporaryDirectory(prefix="faiss_store_") as tmpdir:
                vector_store.save_local(tmpdir)
                for item in Path(tmpdir).iterdir():
                    shutil.copy2(item, target_path / item.name)

        saved = True

    return {
        "vector_store": vector_store,
        "num_documents": len(documents),
        "saved": saved,
    }


# ── Phase 5: Retriever 검색 ─────────────────────────────────
def search_with_retriever(vector_store, query: str, k: int = 3):
    """벡터 스토어에서 Retriever를 생성하고 질의를 검색합니다.

    조건:
      - vector_store.as_retriever(search_kwargs={\"k\": k}) 사용
      - retriever.invoke(query) 로 검색
      - 각 결과의 출처(source)를 metadata에서 추출
      - 반환: dict 형태:
          {
              \"retriever\": Retriever,          — 검색기 인스턴스
              \"results\": list[Document],       — 검색 결과
              \"num_results\": int,              — 결과 수
              \"sources\": list[str],            — 출처 파일명 리스트
          }
    """
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    results = retriever.invoke(query)
    sources = [doc.metadata.get("source", "") for doc in results]

    return {
        "retriever": retriever,
        "results": results,
        "num_results": len(results),
        "sources": sources,
    }


# ── Phase 6: RAG 체인 구성 ──────────────────────────────────
def build_rag_chain(retriever, llm=None):
    """Retriever와 LLM을 연결하는 RAG 체인을 구성합니다.

    조건:
      - llm이 None이면 ChatOpenAI(model=\"gpt-4o-mini\", temperature=0) 생성
      - format_docs 함수: Document 리스트 → 문자열 (출처 포함)
      - ChatPromptTemplate 사용 — system/human 메시지 포함
          - \"context\"와 \"question\" 변수 포함
      - LCEL 파이프라인: retriever | format_docs → prompt → llm → StrOutputParser
      - 반환: dict 형태:
          {
              \"chain\": Runnable,                  — RAG 체인
              \"prompt_template\": ChatPromptTemplate, — 프롬프트 템플릿
          }
    """
    if llm is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    def format_docs(docs):
        return "\n\n".join(
            f"[출처: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
            for doc in docs
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """아래 참고 문서를 기반으로 사용자 질문에 답변하세요.

참고 문서에 없는 내용은 모른다고 답하세요.""",
            ),
            (
                "human",
                "참고 문서:\n{context}\n\n질문: {question}",
            ),
        ]
    )

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return {
        "chain": chain,
        "prompt_template": prompt,
    }
