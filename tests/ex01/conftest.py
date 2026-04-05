"""tests/ex01 공통 설정 — 환경변수 로드 및 경로 설정"""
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
