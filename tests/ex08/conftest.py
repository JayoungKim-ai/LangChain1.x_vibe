"""tests/ex08 공통 설정 — 환경변수 로드 및 경로 설정"""
import sys
from pathlib import Path

import pytest
from dotenv import load_dotenv

# 프로젝트 루트를 Python 경로에 추가
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


@pytest.fixture(scope="session", autouse=True)
def setup_env():
    """모든 테스트 실행 전에 .env를 로드합니다."""
    load_dotenv()


# ── FakeLLM: API 없이 테스트하기 위한 모의 LLM ──────────

class FakeStructuredOutput:
    """with_structured_output을 시뮬레이션하는 모의 객체"""

    def __init__(self, schema_class, llm):
        self.schema_class = schema_class
        self.llm = llm

    def invoke(self, input_dict):
        """스키마 클래스의 인스턴스를 고정 값으로 반환"""
        question = input_dict.get("question", "")

        # 키워드 기반 간단 분류
        if any(w in question for w in ["설치", "기능", "제품", "문서"]):
            intent = "document_qa"
        elif any(w in question for w in ["계산", "곱하기", "더하기", "얼마"]):
            intent = "calculation"
        elif any(w in question for w in ["연락처", "전화", "이메일", "번호"]):
            intent = "contact"
        else:
            intent = "general"

        return self.schema_class(
            intent=intent,
            confidence=0.9,
            reasoning="테스트 분류",
        )


class FakeChatModel:
    """API 호출 없이 동작하는 모의 ChatOpenAI"""

    def __init__(self, **kwargs):
        self.model = kwargs.get("model", "gpt-4o-mini")
        self.temperature = kwargs.get("temperature", 0)
        self._structured_schema = None

    def with_structured_output(self, schema):
        """with_structured_output 시뮬레이션"""
        self._structured_schema = schema
        return FakeStructuredOutput(schema, self)

    def invoke(self, messages):
        """간단한 고정 응답"""
        from langchain_core.messages import AIMessage

        return AIMessage(content="테스트 응답입니다.")

    def __or__(self, other):
        """LCEL 파이프라인 | 연산자 지원"""
        from langchain_core.runnables import RunnableSequence

        return RunnableSequence(first=self, last=other)


# ── 공통 Fixture ────────────────────────────────────────

@pytest.fixture
def fake_llm():
    """API 없이 동작하는 FakeChatModel 인스턴스"""
    return FakeChatModel(model="gpt-4o-mini", temperature=0)


@pytest.fixture
def sample_questions():
    """테스트용 질문 목록 (의도별)"""
    return {
        "document_qa": "제품 설치 요구사항이 뭐야?",
        "calculation": "100 곱하기 12는?",
        "contact": "고객센터 전화번호 알려줘",
        "general": "안녕하세요!",
    }
