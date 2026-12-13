from __future__ import annotations

from typing import Any

import pytest
from pydantic import Field

from nas.adk import Agent, Event, Runner
from nas.adk.models.base_llm import BaseLlm, LlmRequest, LlmResponse
from nas.adk.runners import ContextCompactor
from nas.adk.runners.compaction import COMPACTION_EVENT, SUMMARY_NAME
from nas.adk.sessions import InMemorySessionService


class RecordingLlm(BaseLlm):
    model: str = "offline"
    responses: list[LlmResponse] = Field(default_factory=list)
    requests: list[LlmRequest] = Field(default_factory=list)

    async def generate_content_async(self, request: LlmRequest) -> LlmResponse:
        self.requests.append(request.model_copy(deep=True))
        return self.responses.pop(0) if self.responses else LlmResponse(content="ok")


class FailingLlm(BaseLlm):
    model: str = "broken"

    async def generate_content_async(self, request: LlmRequest) -> LlmResponse:
        raise RuntimeError("provider down")


def _seed(service: InMemorySessionService, turns: int, size: int) -> str:
    session = service.create_session("app", "u", "s")
    for index in range(turns):
        session.events.append(Event(author="user", role="user", content=f"q{index} " + "x" * size,
                                    invocation_id=f"h{index}"))
        session.events.append(Event(author="assistant", role="assistant",
                                    content=f"a{index} " + "y" * size, invocation_id=f"h{index}"))
    return session.id


def _runner(agent_model: BaseLlm, compactor: ContextCompactor | None, service: Any,
            max_context_tokens: int = 2000) -> Runner:
    agent = Agent(name="assistant", model=agent_model, instruction="Be helpful.")
    return Runner(app_name="app", agent=agent, session_service=service,
                  max_context_tokens=max_context_tokens, compactor=compactor)


async def _run(runner: Runner, session_id: str, text: str) -> list[Event]:
    return [event async for event in runner.run_async("u", session_id, message=text)]


@pytest.mark.asyncio
async def test_old_turns_are_replaced_by_a_summary() -> None:
    service = InMemorySessionService()
    session_id = _seed(service, turns=6, size=600)
    agent_model = RecordingLlm()
    summarizer = RecordingLlm(responses=[LlmResponse(content="- The user asked about q0..q3.")])
    runner = _runner(agent_model, ContextCompactor(model=summarizer, keep_turns=2), service)

    events = await _run(runner, session_id, "next question")

    compactions = [e for e in events if e.type == COMPACTION_EVENT]
    assert len(compactions) == 1
    assert compactions[0].metrics["compacted_messages"] == 8
    # El resumen recibe los turnos antiguos, no los recientes.
    transcript = summarizer.requests[0].messages[1]["content"]
    assert "q0" in transcript and "q3" in transcript and "q4" not in transcript

    sent = agent_model.requests[0].messages
    summaries = [m for m in sent if m.get("name") == SUMMARY_NAME]
    assert len(summaries) == 1 and "q0..q3" in summaries[0]["content"]
    contents = " ".join(str(m.get("content")) for m in sent if m["role"] != "system")
    assert "q0 " not in contents and "q4 " in contents and "q5 " in contents
    assert sent[-1] == {"role": "user", "content": "next question"}


@pytest.mark.asyncio
async def test_small_conversations_are_not_compacted() -> None:
    service = InMemorySessionService()
    session_id = _seed(service, turns=6, size=10)
    summarizer = RecordingLlm()
    runner = _runner(RecordingLlm(), ContextCompactor(model=summarizer), service)

    events = await _run(runner, session_id, "hi")

    assert not [e for e in events if e.type == COMPACTION_EVENT]
    assert summarizer.requests == []


@pytest.mark.asyncio
async def test_failure_falls_back_to_truncation() -> None:
    service = InMemorySessionService()
    session_id = _seed(service, turns=6, size=600)
    agent_model = RecordingLlm()
    runner = _runner(agent_model, ContextCompactor(model=FailingLlm()), service)

    events = await _run(runner, session_id, "next")

    assert not [e for e in events if e.type == COMPACTION_EVENT]
    assert events[-1].final and events[-1].type == "message"
    assert not [m for m in agent_model.requests[0].messages if m.get("name") == SUMMARY_NAME]


@pytest.mark.asyncio
async def test_seeded_summary_covers_everything_before_it() -> None:
    """Un host sin estado siembra el resumen guardado y solo los mensajes posteriores."""
    service = InMemorySessionService()
    session = service.create_session("app", "u", "s")
    session.events.append(Event(author="runner", role="system", type=COMPACTION_EVENT,
                                content="Earlier: the user likes Lisbon."))
    session.events.append(Event(author="user", role="user", content="recent q", invocation_id="h"))
    session.events.append(Event(author="assistant", role="assistant", content="recent a",
                                invocation_id="h"))
    agent_model = RecordingLlm()
    runner = _runner(agent_model, None, service, max_context_tokens=16000)

    await _run(runner, session.id, "and now?")

    sent = agent_model.requests[0].messages
    assert sent[0]["content"] == "Be helpful."
    assert sent[1]["name"] == SUMMARY_NAME and "Lisbon" in sent[1]["content"]
    assert [m["content"] for m in sent[2:]] == ["recent q", "recent a", "and now?"]


@pytest.mark.asyncio
async def test_second_compaction_merges_the_previous_summary() -> None:
    service = InMemorySessionService()
    session_id = _seed(service, turns=6, size=600)
    summarizer = RecordingLlm(responses=[LlmResponse(content="first"), LlmResponse(content="second")])
    runner = _runner(RecordingLlm(), ContextCompactor(model=summarizer, keep_turns=2), service)

    await _run(runner, session_id, "x" * 2500)
    await _run(runner, session_id, "y" * 2500)
    await _run(runner, session_id, "z" * 2500)

    assert len(summarizer.requests) >= 2
    assert '"previous_summary": "first"' in summarizer.requests[1].messages[1]["content"]


def test_invalid_limits_are_rejected() -> None:
    with pytest.raises(ValueError):
        ContextCompactor(model=RecordingLlm(), threshold=0)
    with pytest.raises(ValueError):
        ContextCompactor(model=RecordingLlm(), keep_turns=0)
