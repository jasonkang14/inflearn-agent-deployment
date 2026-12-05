"""챗 엔드포인트 (fastapi-server ~ streaming) — 에이전트를 `POST /chat`으로 감싸고, 만드는 대로 흘려보내고(`/chat/stream`), 저장된 대화를 돌려준다."""

import uuid
from collections.abc import AsyncIterable
from uuid import UUID

from fastapi import APIRouter, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.messages import HumanMessage

from app.schemas import ChatRequest, ChatResponse, Message

router = APIRouter()


async def finish_interrupted_run(agent, config: dict) -> None:
    """끊긴 실행을 마저 끝낸다 (streaming).

    스트림 도중 브라우저가 떠나거나 서버가 재시작되면 실행이 도구 단계에서 멈추고, 저장된 대화에는 결과 없는
    도구 호출이 남는다 → 그 대화의 다음 질문마다 OpenAI 400("No tool output found"). LangGraph는 멈춘 곳을
    기억한다(`state.next`가 비어 있지 않다) — 같은 thread_id로 입력 없이(None) 부르면 거기서부터 이어서 끝낸다.
    새 질문을 붙이기 전에 해야 한다(붙인 뒤에는 결과 없는 호출 뒤에 질문이 쌓여 고칠 수 없다).
    """
    if (await agent.aget_state(config)).next:
        await agent.ainvoke(None, config)


# fastapi-server는 def + invoke였다(FastAPI가 스레드풀에서 돌린다). 그런데 기다리는 요청마다 스레드를 하나씩 붙잡아서
# 프로세스당 동시 처리가 스레드 수(anyio 기본 40)로 묶인다 — 60명 동시: 40명 ~9초, 나머지 20명은 ~22초까지.
# FastAPI 문서(async): await를 지원하는 라이브러리면 async def 안에서 await로 부른다 — LangChain은 ainvoke를 준다.
# 기다리는 모든 단계가 await해야 한다 → 도구도 async(app/agent.py). async def 안에서 동기 invoke를 부르면 서버 전체가 멈춘다.
@router.post("/chat")
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    """첫 엔드포인트. 기동 시 조립해 둔 에이전트(app.state.agent)를 호출한다."""
    agent = request.app.state.agent
    run_id = uuid.uuid4()  # 이 요청의 LangSmith 트레이스 id — 토큰·비용·지연은 LangSmith가 이 런에서 계산한다 (tracing-baseline: 이름은 "chat")
    session_id = req.session_id or uuid.uuid4()  # conversation-memory: 처음 온 사람이면 새 대화를 연다
    request.state.run_id = str(run_id)  # tracing-baseline: 요청 로그 한 줄에 실린다
    await finish_interrupted_run(agent, {"configurable": {"thread_id": str(session_id)}})  # streaming

    # 보내는 건 여전히 이번 메시지 하나 — checkpointer가 thread_id로 지난 메시지를 불러와 앞에 붙이고, 끝나면 새 메시지를 저장한다
    # online-eval: metadata의 prompt = 이 답을 만든 지시문의 이름. replay(scripts/prompt_improve.py)가 트레이스에서 읽어 지시문별로 나눠 센다
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content=req.message)]},
        {
            "run_id": run_id,
            "run_name": "chat",  # 무슨 실행인지 — 모든 요청이 같은 이름이라 LangSmith에서 한데 묶인다
            "metadata": {"user_id": "user_id", "team": "team", "prompt": request.app.state.prompt},  # 누구의 요청인지 — LangSmith에서 이 키로 거른다
            "configurable": {"thread_id": str(session_id)},
        },
    )

    return ChatResponse(answer=result["messages"][-1].text, session_id=session_id, run_id=run_id, cached=result.get("cached", False))


# streaming: 같은 에이전트를 만드는 대로 흘려보낸다 — FastAPI 문서(Server-Sent Events)의 POST 예제 그대로: response_class + yield.
# 이벤트는 넷: session(맨 먼저 — 끊겨도 화면이 id를 안다) · tool(도구를 시작할 때) · token(답의 조각) · done(끝).
@router.post("/chat/stream", response_class=EventSourceResponse)
async def chat_stream(req: ChatRequest, request: Request) -> AsyncIterable[ServerSentEvent]:
    agent = request.app.state.agent
    run_id = uuid.uuid4()
    session_id = req.session_id or uuid.uuid4()
    request.state.run_id = str(run_id)
    yield ServerSentEvent(data={"session_id": str(session_id)}, event="session")
    await finish_interrupted_run(agent, {"configurable": {"thread_id": str(session_id)}})

    cached = False
    # stream_mode 둘을 한 번에(LangChain 문서의 version="v2" — 조각마다 {"type", "data"}):
    # "messages" = LLM이 내는 토큰 · "updates" = 그래프 한 단계가 끝날 때의 결과
    async for part in agent.astream(
        {"messages": [HumanMessage(content=req.message)]},
        {
            "run_id": run_id,
            "run_name": "chat",
            "metadata": {"user_id": "user_id", "team": "team", "prompt": request.app.state.prompt},
            "configurable": {"thread_id": str(session_id)},
        },
        stream_mode=["messages", "updates"],
        version="v2",
    ):
        if part["type"] == "messages":
            token, metadata = part["data"]
            # 도구 안의 LLM 호출(FAQ 판정 'Yes'/'No', 문서 이름)도 토큰을 낸다 → 에이전트의 model 단계에서 나온 글자만 보낸다
            if metadata["langgraph_node"] == "model" and token.text:
                yield ServerSentEvent(data=token.text, event="token")
        elif part["type"] == "updates":
            # model 단계가 도구를 부르기로 했다 = 이제 도구가 돈다
            for node, update in part["data"].items():
                if node == "model" and update:
                    for call in update["messages"][-1].tool_calls:
                        yield ServerSentEvent(data=call["name"], event="tool")
                # redis-cache: 캐시에서 나온 답은 LLM이 만든 게 아니라 토큰으로 오지 않는다 → 캐시 단계의 결과를 통째로 보낸다
                elif node == "lookup.before_agent" and update.get("cached"):
                    cached = True
                    yield ServerSentEvent(data=update["messages"][-1].text, event="token")

    yield ServerSentEvent(data={"run_id": str(run_id), "cached": cached}, event="done")


@router.get("/sessions/{session_id}/messages")
async def get_messages(session_id: UUID, request: Request) -> list[Message]:
    """저장된 대화 (conversation-memory) — 새로고침한 화면이 말풍선을 다시 그릴 수 있게. 모르는 id면 빈 목록."""
    state = await request.app.state.agent.aget_state({"configurable": {"thread_id": str(session_id)}})
    # 상태에는 도구 호출(ai + tool_calls)과 도구 결과(tool)도 들어 있다 → 사람 말과 도구를 안 부른 ai(최종 답)만 남긴다
    return [
        Message(role="user" if m.type == "human" else "assistant", content=m.text)
        for m in state.values.get("messages", [])
        if m.type == "human" or (m.type == "ai" and not m.tool_calls)
    ]
