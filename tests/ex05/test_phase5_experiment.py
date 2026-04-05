"""Phase 5 테스트: chunk_size 실험이 올바르게 수행되는가?"""
from ex05_rag_prep import load_documents, experiment_chunk_sizes


# ── 단위 테스트 ──────────────────────────────────────────

def test_experiment_chunk_sizes는_None이_아니다():
    docs = load_documents()
    result = experiment_chunk_sizes(docs)
    assert result is not None, "experiment_chunk_sizes()가 None을 반환합니다"


def test_experiment_chunk_sizes는_리스트를_반환한다():
    docs = load_documents()
    result = experiment_chunk_sizes(docs)
    assert isinstance(result, list), f"list가 아닙니다: {type(result)}"


def test_기본값으로_3개_결과를_반환한다():
    docs = load_documents()
    result = experiment_chunk_sizes(docs)
    assert len(result) == 3, f"3개의 결과를 반환해야 합니다. 현재: {len(result)}"


def test_각_결과에_필수_키가_있다():
    docs = load_documents()
    result = experiment_chunk_sizes(docs)
    for item in result:
        for key in ["chunk_size", "chunk_overlap", "num_chunks", "avg_length"]:
            assert key in item, f"'{key}' 키가 없습니다: {list(item.keys())}"


def test_chunk_size가_작을수록_청크_수가_많다():
    docs = load_documents()
    result = experiment_chunk_sizes(docs, sizes=[200, 800])
    small = [r for r in result if r["chunk_size"] == 200][0]
    large = [r for r in result if r["chunk_size"] == 800][0]
    assert small["num_chunks"] > large["num_chunks"], \
        f"200({small['num_chunks']}개)이 800({large['num_chunks']}개)보다 청크가 많아야 합니다"


def test_overlap은_size의_20퍼센트이다():
    docs = load_documents()
    result = experiment_chunk_sizes(docs, sizes=[200, 400, 800])
    for item in result:
        expected_overlap = int(item["chunk_size"] * 0.2)
        assert item["chunk_overlap"] == expected_overlap, \
            f"overlap={item['chunk_overlap']}이어야 하지만, 예상={expected_overlap}"


def test_avg_length가_양수이다():
    docs = load_documents()
    result = experiment_chunk_sizes(docs)
    for item in result:
        assert item["avg_length"] > 0, \
            f"avg_length가 양수여야 합니다: {item['avg_length']}"


def test_커스텀_sizes를_전달할_수_있다():
    docs = load_documents()
    result = experiment_chunk_sizes(docs, sizes=[300, 600])
    assert len(result) == 2, f"2개의 결과를 반환해야 합니다. 현재: {len(result)}"
    sizes_returned = [r["chunk_size"] for r in result]
    assert 300 in sizes_returned and 600 in sizes_returned, \
        f"전달한 sizes와 일치하지 않습니다: {sizes_returned}"
