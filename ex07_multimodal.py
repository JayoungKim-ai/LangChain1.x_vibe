"""07_exercise 실습 — 멀티모달 (이미지 + 텍스트)

각 Phase의 함수를 구현하세요.
테스트: python -m pytest tests/ex07/ -v
"""

import base64
from io import BytesIO

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


# ── Phase 2: URL 기반 멀티모달 메시지 생성 ─────────────────
def create_image_message(image_url: str, prompt_text: str):
    """URL 이미지와 텍스트를 포함한 멀티모달 HumanMessage를 생성합니다.

    조건:
      - HumanMessage 사용 (langchain_core.messages)
      - content를 리스트로 구성: [텍스트 블록, 이미지 블록]
      - 텍스트 블록: {"type": "text", "text": prompt_text}
      - 이미지 블록: {"type": "image_url", "image_url": {"url": image_url}}
      - 반환: HumanMessage 인스턴스
    """
    return HumanMessage(
        content=[
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]
    )


# ── Phase 3: 이미지 Base64 인코딩 ───────────────────────────
def encode_image_to_base64(image) -> str:
    """PIL Image를 Base64 문자열로 인코딩합니다.

    조건:
      - BytesIO 버퍼에 PNG 형식으로 저장
      - base64.b64encode()로 인코딩
      - .decode("utf-8")로 문자열 변환
      - 반환: Base64 인코딩된 문자열 (접두사 없이 순수 base64)
    """
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# ── Phase 4: Base64 이미지 메시지 생성 ──────────────────────
def create_base64_image_message(image_base64: str, prompt_text: str):
    """Base64 인코딩된 이미지와 텍스트를 포함한 HumanMessage를 생성합니다.

    조건:
      - HumanMessage 사용 (langchain_core.messages)
      - content를 리스트로 구성: [텍스트 블록, 이미지 블록]
      - 이미지 URL 형식: \"data:image/png;base64,{image_base64}\"
      - 반환: HumanMessage 인스턴스
    """
    return HumanMessage(
        content=[
            {"type": "text", "text": prompt_text},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image_base64}"},
            },
        ]
    )


# ── Phase 5: 분석 프롬프트 조합 ─────────────────────────────
def create_analysis_messages(image_base64: str, prompt_text: str, system_prompt: str):
    """SystemMessage와 이미지 HumanMessage를 조합하여 분석 메시지를 생성합니다.

    조건:
      - SystemMessage 사용: system_prompt 내용으로 역할/형식 지정
      - HumanMessage 사용: prompt_text + Base64 이미지 포함
      - 이미지 URL 형식: \"data:image/png;base64,{image_base64}\"
      - 반환: [SystemMessage, HumanMessage] 리스트
    """
    return [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=[
                {"type": "text", "text": prompt_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_base64}"},
                },
            ]
        ),
    ]


# ── Phase 6: 구조화 비전 체인 ───────────────────────────────
def build_structured_vision(llm=None):
    """Pydantic 모델과 with_structured_output을 사용하여 구조화 비전 체인을 구성합니다.

    조건:
      - llm이 None이면 ChatOpenAI(model=\"gpt-4o-mini\", temperature=0) 생성
      - ImageAnalysis Pydantic 모델 정의:
          - objects: list[str]    — 이미지에 보이는 주요 객체
          - dominant_color: str   — 지배적인 색상
          - mood: str             — 이미지 분위기
      - llm.with_structured_output(ImageAnalysis)로 구조화 LLM 생성
      - 반환: dict 형태:
          {
              \"structured_llm\": Runnable,  — 구조화 출력 LLM
              \"model_class\": type,         — ImageAnalysis 클래스
          }
    """
    if llm is None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    class ImageAnalysis(BaseModel):
        """이미지 분석 결과를 담는 구조화 모델"""

        objects: list[str] = Field(description="이미지에 보이는 주요 객체")
        dominant_color: str = Field(description="지배적인 색상")
        mood: str = Field(description="이미지 분위기")

    structured_llm = llm.with_structured_output(ImageAnalysis)

    return {
        "structured_llm": structured_llm,
        "model_class": ImageAnalysis,
    }
