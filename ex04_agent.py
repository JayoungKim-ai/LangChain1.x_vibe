"""04_exercise 실습 — Tool Calling과 단일 에이전트

각 Phase의 함수를 구현하세요.
테스트: python -m pytest tests/ex04/ -v
"""

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent


# ── Phase 2: @tool 데코레이터로 도구 정의 ────────────────
def create_tools():
    """@tool 데코레이터로 3가지 도구를 정의하여 리스트로 반환합니다.

    조건:
      - multiply(a: int, b: int) -> int: "두 수를 곱합니다." → a * b
      - add(a: int, b: int) -> int: "두 수를 더합니다." → a + b
      - get_company_info(field: str) -> str:
          "회사 정보를 조회합니다. field: name, phone, email, hours 중 하나"
          info = {
              "name": "테크AI 주식회사",
              "phone": "02-1234-5678",
              "email": "support@techai.co.kr",
              "hours": "평일 09:00~18:00, 주말 휴무",
          }
          → info.get(field, f"'{field}'에 해당하는 정보가 없습니다.")
      - 반환: [multiply, add, get_company_info] 리스트
    """
    @tool
    def multiply(a: int, b: int) -> int:
        """두 수를 곱합니다."""
        return a * b

    @tool
    def add(a: int, b: int) -> int:
        """두 수를 더합니다."""
        return a + b

    @tool
    def get_company_info(field: str) -> str:
        """회사 정보를 조회합니다. field: name, phone, email, hours 중 하나"""
        info = {
            "name": "테크AI 주식회사",
            "phone": "02-1234-5678",
            "email": "support@techai.co.kr",
            "hours": "평일 09:00~18:00, 주말 휴무",
        }
        return info.get(field, f"'{field}'에 해당하는 정보가 없습니다.")

    return [multiply, add, get_company_info]


# ── Phase 3: 모델에 도구 바인딩 ─────────────────────────
def create_tool_llm():
    """ChatOpenAI에 도구를 바인딩하여 반환합니다.

    조건:
      - ChatOpenAI(model="gpt-4o-mini", temperature=0) 생성
      - create_tools()로 도구 리스트 획득
      - llm.bind_tools(tools) 호출
      - 반환: (tools, tool_llm) 튜플
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    tools = create_tools()
    tool_llm = llm.bind_tools(tools)
    return tools, tool_llm


# ── Phase 4: tool_calls 응답 분석 ───────────────────────
def analyze_tool_calls(question: str):
    """질문을 tool_llm에 보내고 tool_calls 정보를 분석합니다.

    조건:
      - create_tool_llm()으로 tools, tool_llm 획득
      - tool_llm.invoke(question) 호출
      - 반환: dict 형태:
          {
              "has_tool_calls": bool,      — tool_calls가 비어있지 않으면 True
              "tool_names": list[str],     — 호출된 도구 이름 리스트
              "tool_args": list[dict],     — 호출된 도구 인자 리스트
              "content": str,              — 응답 텍스트
          }
    """
    _, tool_llm = create_tool_llm()
    response = tool_llm.invoke(question)
    tool_calls = getattr(response, "tool_calls", []) or []

    return {
        "has_tool_calls": len(tool_calls) > 0,
        "tool_names": [tc["name"] for tc in tool_calls],
        "tool_args": [tc["args"] for tc in tool_calls],
        "content": response.content,
    }


# ── Phase 5: ReAct 에이전트 생성 ────────────────────────
def create_react_agent():
    """create_agent()로 ReAct 에이전트를 생성합니다.

    조건:
      - ChatOpenAI(model="gpt-4o-mini", temperature=0) 생성
      - create_tools()로 도구 리스트 획득
      - from langchain.agents import create_agent
      - agent = create_agent(llm, tools)
      - 반환: agent (Runnable)
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    tools = create_tools()
    agent = create_agent(llm, tools)
    return agent


# ── Phase 6: 에이전트 실행 + 결과 추출 ──────────────────
def run_agent(question: str):
    """에이전트에 질문을 보내고 최종 답변을 추출합니다.

    조건:
      - create_react_agent()로 agent 획득
      - agent.invoke({"messages": [HumanMessage(content=question)]})
      - 반환: dict 형태:
          {
              "answer": str,       — 마지막 메시지의 content (최종 답변)
              "num_messages": int,  — 전체 메시지 수
              "tool_used": bool,    — ToolMessage가 1개 이상이면 True
          }
    """
    agent = create_react_agent()
    result = agent.invoke({"messages": [HumanMessage(content=question)]})
    messages = result["messages"]

    return {
        "answer": messages[-1].content,
        "num_messages": len(messages),
        "tool_used": any(isinstance(msg, ToolMessage) for msg in messages),
    }
