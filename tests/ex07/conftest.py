"""tests/ex07 공통 설정 — 환경변수 로드 및 경로 설정"""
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


# ── 테스트용 이미지 생성 Fixture ─────────────────────────

@pytest.fixture
def sample_image():
    """테스트용 200×200 빨간 사각형 PIL Image"""
    from PIL import Image

    return Image.new("RGB", (200, 200), color=(255, 0, 0))


@pytest.fixture
def small_image():
    """테스트용 50×50 파란 사각형 PIL Image"""
    from PIL import Image

    return Image.new("RGB", (50, 50), color=(0, 0, 255))


@pytest.fixture
def sample_base64(sample_image):
    """sample_image의 Base64 인코딩 문자열"""
    import base64
    from io import BytesIO

    buffer = BytesIO()
    sample_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@pytest.fixture
def sample_url():
    """테스트용 이미지 URL"""
    return "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/300px-PNG_transparency_demonstration_1.png"


@pytest.fixture
def sample_prompt():
    """테스트용 프롬프트 텍스트"""
    return "이 이미지를 분석해줘."


@pytest.fixture
def sample_system_prompt():
    """테스트용 시스템 프롬프트"""
    return """너는 이미지 분석 전문가야.

분석 결과를 다음 형식으로 제공해:
1. 주요 객체: (이미지에 보이는 핵심 객체)
2. 색상 팔레트: (주요 색상 나열)
3. 분위기: (이미지의 전체적인 느낌)
4. 활용 제안: (이 이미지를 어디에 활용할 수 있는지)"""
