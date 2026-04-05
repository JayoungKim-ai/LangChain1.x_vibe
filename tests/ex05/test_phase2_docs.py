"""Phase 2 테스트: 샘플 문서가 올바르게 생성되었는가?"""
import shutil
from pathlib import Path

import pytest

from ex05_rag_prep import create_sample_docs

TEST_DIR = "test_project_docs_phase2"


@pytest.fixture(autouse=True)
def cleanup():
    """테스트 후 임시 폴더 정리."""
    yield
    if Path(TEST_DIR).exists():
        shutil.rmtree(TEST_DIR)


# ── 단위 테스트 ──────────────────────────────────────────

def test_create_sample_docs는_None이_아니다():
    result = create_sample_docs(TEST_DIR)
    assert result is not None, "create_sample_docs()가 None을 반환합니다"


def test_create_sample_docs는_리스트를_반환한다():
    result = create_sample_docs(TEST_DIR)
    assert isinstance(result, list), f"list가 아닙니다: {type(result)}"
    assert len(result) == 3, f"3개의 파일을 반환해야 합니다. 현재: {len(result)}"


def test_폴더가_생성된다():
    create_sample_docs(TEST_DIR)
    assert Path(TEST_DIR).is_dir(), f"'{TEST_DIR}' 폴더가 존재하지 않습니다"


def test_파일_이름이_올바르다():
    result = create_sample_docs(TEST_DIR)
    names = sorted([Path(p).name for p in result])
    expected = sorted(["product_manual.txt", "faq.txt", "company_info.txt"])
    assert names == expected, f"파일 이름이 다릅니다: {names}"


def test_product_manual에_핵심_내용이_있다():
    create_sample_docs(TEST_DIR)
    content = (Path(TEST_DIR) / "product_manual.txt").read_text(encoding="utf-8")
    assert "테크AI" in content or "스마트 어시스턴트" in content, \
        f"product_manual.txt에 핵심 내용이 없습니다: {content[:100]}"


def test_faq에_핵심_내용이_있다():
    create_sample_docs(TEST_DIR)
    content = (Path(TEST_DIR) / "faq.txt").read_text(encoding="utf-8")
    assert "자주 묻는 질문" in content or "FAQ" in content, \
        f"faq.txt에 핵심 내용이 없습니다: {content[:100]}"


def test_company_info에_핵심_내용이_있다():
    create_sample_docs(TEST_DIR)
    content = (Path(TEST_DIR) / "company_info.txt").read_text(encoding="utf-8")
    assert "테크AI" in content or "주식회사" in content, \
        f"company_info.txt에 핵심 내용이 없습니다: {content[:100]}"


def test_파일이_UTF8로_읽을_수_있다():
    create_sample_docs(TEST_DIR)
    for fname in ["product_manual.txt", "faq.txt", "company_info.txt"]:
        content = (Path(TEST_DIR) / fname).read_text(encoding="utf-8")
        assert len(content) > 10, f"{fname}의 내용이 너무 짧습니다: {len(content)}자"
