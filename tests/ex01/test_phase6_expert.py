"""Phase 6 테스트: 전문가 체인 — 나만의 체인을 만들 수 있는가?"""
from ex01_chain import create_expert_chain


def test_create_expert_chain은_None이_아니다():
    chain = create_expert_chain()
    assert chain is not None, "create_expert_chain()이 None을 반환합니다"


def test_expert_chain은_Runnable이다():
    from langchain_core.runnables import Runnable

    chain = create_expert_chain()
    assert isinstance(chain, Runnable), f"Runnable이 아닙니다: {type(chain)}"


def test_expert_chain은_3개_변수로_invoke된다():
    chain = create_expert_chain()
    result = chain.invoke({
        "domain": "요리",
        "topic": "김치찌개",
        "style": "초보자도 따라할 수 있게",
    })
    assert isinstance(result, str), f"str이 아닙니다: {type(result)}"
    assert len(result) > 10, f"응답이 너무 짧습니다 (10자 이상): {result}"


def test_expert_chain은_다른_분야에서도_동작한다():
    chain = create_expert_chain()
    result = chain.invoke({
        "domain": "여행",
        "topic": "제주도",
        "style": "3일 코스로",
    })
    assert isinstance(result, str), f"str이 아닙니다: {type(result)}"
    assert len(result) > 10, f"응답이 너무 짧습니다 (10자 이상): {result}"
