"""Phase 6 테스트: PyPDFLoader로 PDF 로딩이 올바른가?"""
import pytest
from pathlib import Path

from ex05_rag_prep import load_pdf_pages


# ── 샘플 PDF 생성 픽스처 ─────────────────────────────────

@pytest.fixture(scope="module")
def sample_pdf(tmp_path_factory):
    """테스트용 간단한 PDF 파일을 생성합니다."""
    try:
        from reportlab.pdfgen import canvas as rl_canvas
    except ImportError:
        pytest.skip("reportlab이 설치되어 있지 않습니다")

    pdf_path = tmp_path_factory.mktemp("pdf") / "sample.pdf"
    c = rl_canvas.Canvas(str(pdf_path))

    # 한글 폰트 대신 기본 영문 텍스트 + 한국어 혼합
    c.drawString(100, 750, "TechAI Product Manual - Page 1")
    c.drawString(100, 700, "This is a test document for RAG prep exercise.")
    c.showPage()
    c.drawString(100, 750, "TechAI Product Manual - Page 2")
    c.drawString(100, 700, "Second page with additional content.")
    c.showPage()
    c.save()

    return str(pdf_path)


# ── 단위 테스트 ──────────────────────────────────────────

def test_load_pdf_pages는_None이_아니다(sample_pdf):
    result = load_pdf_pages(sample_pdf)
    assert result is not None, "load_pdf_pages()가 None을 반환합니다"


def test_load_pdf_pages는_dict를_반환한다(sample_pdf):
    result = load_pdf_pages(sample_pdf)
    assert isinstance(result, dict), f"dict가 아닙니다: {type(result)}"


def test_dict에_필수_키가_있다(sample_pdf):
    result = load_pdf_pages(sample_pdf)
    for key in ["pages", "num_pages", "first_page_preview"]:
        assert key in result, f"'{key}' 키가 없습니다: {list(result.keys())}"


def test_pages가_리스트이다(sample_pdf):
    result = load_pdf_pages(sample_pdf)
    assert isinstance(result["pages"], list), f"pages가 list가 아닙니다"
    assert result["num_pages"] == len(result["pages"]), "num_pages와 pages 길이가 다릅니다"


def test_2페이지_PDF를_로드한다(sample_pdf):
    result = load_pdf_pages(sample_pdf)
    assert result["num_pages"] == 2, f"2페이지여야 합니다. 현재: {result['num_pages']}"


def test_first_page_preview가_문자열이다(sample_pdf):
    result = load_pdf_pages(sample_pdf)
    assert isinstance(result["first_page_preview"], str), "first_page_preview가 str이 아닙니다"
    assert len(result["first_page_preview"]) > 0, "first_page_preview가 비어있습니다"
