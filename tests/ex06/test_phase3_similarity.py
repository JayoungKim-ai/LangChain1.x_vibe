"""Phase 3 테스트: 코사인 유사도 비교 — 임베딩 벡터 간 유사도가 올바른가?"""
from ex06_vectorstore import embed_and_compare


# ── 단위 테스트 (FakeEmbeddings 사용, API 호출 없음) ──────

def test_embed_and_compare는_None이_아니다(fake_embeddings, sample_texts):
    result = embed_and_compare(fake_embeddings, sample_texts)
    assert result is not None, "embed_and_compare()가 None을 반환합니다"


def test_결과는_리스트다(fake_embeddings, sample_texts):
    result = embed_and_compare(fake_embeddings, sample_texts)
    assert isinstance(result, list), f"리스트가 아닙니다: {type(result)}"


def test_결과가_비어있지_않다(fake_embeddings, sample_texts):
    result = embed_and_compare(fake_embeddings, sample_texts)
    assert len(result) > 0, "결과가 비어있습니다"


def test_각_항목은_딕셔너리다(fake_embeddings, sample_texts):
    result = embed_and_compare(fake_embeddings, sample_texts)
    for item in result:
        assert isinstance(item, dict), f"딕셔너리가 아닙니다: {type(item)}"


def test_필수_키가_포함되어_있다(fake_embeddings, sample_texts):
    result = embed_and_compare(fake_embeddings, sample_texts)
    for item in result:
        assert "text_a" in item, "'text_a' 키가 없습니다"
        assert "text_b" in item, "'text_b' 키가 없습니다"
        assert "similarity" in item, "'similarity' 키가 없습니다"


def test_유사도는_유효_범위_내다(fake_embeddings, sample_texts):
    result = embed_and_compare(fake_embeddings, sample_texts)
    for item in result:
        sim = item["similarity"]
        assert isinstance(sim, float), f"유사도가 float이 아닙니다: {type(sim)}"
        assert -1.0 <= sim <= 1.0 + 1e-9, f"유사도 범위 초과: {sim}"


def test_3개_텍스트는_3개_쌍을_생성한다(fake_embeddings, sample_texts):
    """C(3, 2) = 3"""
    result = embed_and_compare(fake_embeddings, sample_texts)
    assert len(result) == 3, f"3개 쌍이어야 하는데 {len(result)}개입니다"


def test_2개_텍스트는_1개_쌍을_생성한다(fake_embeddings):
    """C(2, 2) = 1"""
    texts = ["첫 번째 문장", "두 번째 문장"]
    result = embed_and_compare(fake_embeddings, texts)
    assert len(result) == 1, f"1개 쌍이어야 하는데 {len(result)}개입니다"
