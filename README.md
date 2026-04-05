# LangChain 1.x와 바이브 코딩으로 배우는 AI 서비스 개발

> 과정 기간: 2일 (총 16시간)
> 수준: 입문 ~ 중급 (Python 기초 지식 필요)
> 목표: LangChain 1.x를 활용해 RAG, 에이전트, 멀티모달 기반 AI 서비스를 처음부터 끝까지 구현


## 이 과정에서 만드는 것
## 목차

- [이 과정에서 만드는 것](#이-과정에서-만드는-것)
- [교육 일정](#교육-일정)
	- [1일차](#1일차)
	- [2일차](#2일차)
- [개발환경 설정](#개발환경-설정)
	- [사전 요구사항](#사전-요구사항)
	- [빠른 시작](#빠른-시작)
	- [API 키 설정](#api-키-설정)
- [기술 스택](#기술-스택)
- [학습 팁](#학습-팁)
- [자주 발생하는 문제](#자주-발생하는-문제)
- [노트북 실행 순서](#노트북-실행-순서)

---

## 이 과정에서 만드는 것

사용자 질문을 받아 의도에 따라 분기하고, 문서 검색(RAG)과 도구 호출을 결합한 AI 문서 도우미 서비스를 구현합니다.

핵심 구성:
- 의도 분류 Router
- 문서 기반 RAG
- Tool Calling Agent
- 대화 이력 기반 응답

---

## 교육 일정

### 1일차
- 10:00 ~ 12:00: `00_environment_setup.ipynb` (OT 및 환경 준비)
- 13:00 ~ 14:00: `01_langchain_concepts.ipynb` (LangChain 1.x 개념)
- 14:00 ~ 15:00: `02_prompting_structured_output.ipynb` (프롬프팅, 구조화 출력)
- 15:00 ~ 16:00: `03_lcel_pipeline.ipynb` (LCEL 파이프라인)
- 16:00 ~ 17:00: `04_tool_calling_agent.ipynb` (Tool Calling, 에이전트)
- 17:00 ~ 18:00: `05_document_loading_rag_prep.ipynb` (문서 로딩, RAG 준비)

### 2일차
- 09:00 ~ 10:30: `06_embedding_retriever_vectorstore.ipynb` (임베딩, 벡터 스토어)
- 10:30 ~ 12:00: `07_multimodal.ipynb` (멀티모달)
- 13:00 ~ 14:00: `08_router_agent.ipynb` (Router Agent)
- 14:00 ~ 16:00: `09_final_project.ipynb` (최종 프로젝트)
- 16:00 ~ 17:00: 과정 정리 및 Q&A

---

## 개발환경 설정

### 사전 요구사항
- OS: Windows 11
- Python: 3.12 이상
- 도구: VS Code, GitHub Copilot (Agent Mode), uv

### 빠른 시작

```bash
# 1) 프로젝트 폴더 이동
cd AS.1.2

# 2) uv로 가상환경 생성 및 활성화
uv venv .venv --python 3.12
.venv\Scripts\activate

# 3) requirements.txt 기반 일괄 설치
uv pip install -r requirements.txt
```

### API 키 설정

프로젝트 루트에 `.env` 파일을 생성하고 아래처럼 입력하세요.

```
OPENAI_API_KEY=sk-...여기에_본인의_API_키_입력...
```

주의:
- `.env` 파일은 저장소에 커밋하지 마세요.
- `.gitignore`에 `.env`가 포함되어 있어야 합니다.

---

## 기술 스택

- Python 3.12
- uv (패키지/가상환경 관리)
- langchain 1.2.14
- langchain-core 1.2.23
- langchain-openai 1.1.12
- langchain-community 0.4.1
- langchain-text-splitters 1.1.1
- langgraph 1.1.4
- openai 2.30.0
- faiss-cpu 1.13.2
- pydantic 2.12.5
- python-dotenv 1.2.2
- pypdf 6.9.2
- beautifulsoup4 4.14.3
- pillow 12.1.1
- httpx 0.28.1

참고:
- 전체 고정 의존성은 `requirements.txt`를 기준으로 관리합니다.

---

## 학습 팁

- 마크다운 셀을 먼저 읽고 코드 셀을 실행하세요.
- 실행 결과를 보고 파라미터를 바꿔 실험해보세요.
- Copilot에게 기능 단위로 구체적인 지시를 주면 학습 효율이 높습니다.

---

## 자주 발생하는 문제

| 문제 | 원인 | 해결 |
|------|------|------|
| `AuthenticationError` | API 키 오류 | `.env` 파일과 키 값 재확인 |
| `ModuleNotFoundError` | 패키지 미설치 | `uv pip install -r requirements.txt` 재실행 |
| `RateLimitError` | API 호출 한도 초과 | 잠시 후 재시도 또는 API 잔액 확인 |
| `FAISS load_local` 오류 | 벡터 인덱스 파일 없음 | 관련 셀을 먼저 실행해 인덱스 생성 |
| 한글 인코딩 오류 | 파일 인코딩 불일치 | `encoding="utf-8"` 지정 |

---

## 노트북 실행 순서

1. `00_environment_setup.ipynb`
2. `01_langchain_concepts.ipynb`
3. `02_prompting_structured_output.ipynb`
4. `03_lcel_pipeline.ipynb`
5. `04_tool_calling_agent.ipynb`
6. `05_document_loading_rag_prep.ipynb`
7. `06_embedding_retriever_vectorstore.ipynb`
8. `07_multimodal.ipynb`
9. `08_router_agent.ipynb`
10. `09_final_project.ipynb`
# Rangchain1.x_vibe
