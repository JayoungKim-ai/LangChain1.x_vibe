"""Phase 4 테스트: StrOutputParser — 문자열이 추출되는가?"""
from langchain_core.messages import AIMessage

from ex01_chain import create_parser


def test_create_parser는_None이_아니다():
    parser = create_parser()
    assert parser is not None, "create_parser()가 None을 반환합니다"


def test_parser는_StrOutputParser_인스턴스다():
    from langchain_core.output_parsers import StrOutputParser

    parser = create_parser()
    assert isinstance(parser, StrOutputParser), f"StrOutputParser가 아닙니다: {type(parser)}"


def test_parser는_AIMessage에서_str을_추출한다():
    parser = create_parser()
    fake = AIMessage(content="LangChain은 LLM 프레임워크입니다.")
    result = parser.invoke(fake)
    assert isinstance(result, str), f"str이 아닙니다: {type(result)}"
    assert result == "LangChain은 LLM 프레임워크입니다.", f"내용이 다릅니다: {result}"
