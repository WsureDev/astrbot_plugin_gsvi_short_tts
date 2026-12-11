"""Exercise typed 4.30 output and the retained 4.28 output lane offline."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import unittest
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class Chain:
    def __init__(self, chain=(), type=None):
        self.chain = list(chain)
        self.type = type

    def message(self, text):
        self.chain.append(text)
        return self

    def derive(self, chain):
        return Chain(chain, self.type)


@dataclass
class Response:
    type: str
    data: dict


@dataclass
class Reasoning:
    text: str


class State(Enum):
    DONE = "done"


class Runner:
    @classmethod
    def __class_getitem__(cls, item):
        return cls

    def __init__(self, events, *, final="answer", streaming=False, enabled=True):
        self.events = events
        self.streaming = streaming
        self.req = object()
        self.extra = {}
        self.event = SimpleNamespace(get_extra=self.extra.get, set_extra=self.extra.__setitem__)
        self.run_context = SimpleNamespace(context=SimpleNamespace(event=self.event))
        if enabled:
            self.extra[GATE.REQUEST_KEY] = self.req
        self._state = State.DONE
        self.finished = True
        self.aborted = False
        self.final = None
        if final is not None:
            self.final = SimpleNamespace(role="assistant", result_chain=Chain([final]))

    async def step(self):
        for event in self.events:
            yield event

    async def _iter_tool_executor_results(self, executor):
        async for item in executor:
            yield item

    def done(self):
        return self.finished

    def was_aborted(self):
        return self.aborted

    def get_final_llm_resp(self):
        return self.final


def load_gate():
    exports = {
        "astrbot.api": {"logger": SimpleNamespace(debug=lambda *args: None)},
        "astrbot.core.agent.response": {"AgentResponse": Response, "AgentResponseData": dict},
        "astrbot.core.agent.runners.base": {"AgentState": State},
        "astrbot.core.agent.runners.tool_loop_agent_runner": {"ToolLoopAgentRunner": Runner},
        "astrbot.core.astr_agent_context": {"AstrAgentContext": object},
        "astrbot.core.message.message_event_result": {"MessageChain": Chain},
        "astrbot.core.provider.entities": {"ProviderRequest": object},
        "astrbot.core.agent.output": {"ReasoningOutput": Reasoning},
        "astrbot.core.agent_output_content": {"chain_from_content": lambda content: Chain(content)},
    }
    modules = {}
    for name, values in exports.items():
        for index in range(1, len(name.split(".")) + 1):
            key = ".".join(name.split(".")[:index])
            modules.setdefault(key, ModuleType(key))
        modules[name].__dict__.update(values)
    package = ModuleType("native_gate_test")
    package.__path__ = [str(ROOT)]
    modules[package.__name__] = package
    origins = ModuleType(package.__name__ + ".origins")
    origins.CURRENT_TOOL = ContextVar("test_tool", default=None)
    origins.ToolDelivery = SimpleNamespace
    origins.agent_origin = lambda event: None
    origins.event_skip_reason = lambda event: None
    origins.origin_scope = lambda source: nullcontext()
    modules[origins.__name__] = origins
    filename = "output_gate.py"
    if (ROOT / "reply_gate.py").exists():
        filename = "reply_gate.py"
    spec = importlib.util.spec_from_file_location(package.__name__ + ".gate", ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module, modules


GATE, MODULES = load_gate()


def snapshot(*content, status="completed"):
    # Typed events intentionally have no legacy .data attribute.
    return SimpleNamespace(type="message.completed", content=content, status=status)


async def collect(runner):
    return [response async for response in runner.step()]


class NativeOutputTests(unittest.TestCase):
    def setUp(self):
        gate_type = getattr(GATE, "OutputGate", None)
        if gate_type is None:
            gate_type = GATE.FinalReplyGate
        self.gate = gate_type()
        self.gate.install()
        self.modules = patch.dict(sys.modules, MODULES)
        self.modules.start()

    def tearDown(self):
        self.gate.uninstall()
        self.modules.stop()

    def test_native_intermediate_text_reasoning_and_tool_status_are_suppressed(self):
        events = [SimpleNamespace(type=kind) for kind in (
            "text.delta", "reasoning.delta", "tool.started", "tool.finished", "tool.rejected",
        )]
        runner = Runner([*events, snapshot("intermediate")])
        result = asyncio.run(collect(runner))
        self.assertEqual([item.type for item in result], ["llm_result"])
        self.assertEqual(result[0].data["chain"].chain, ["answer"])

    def test_streaming_has_one_final_result_for_each_framework_lane(self):
        runner = Runner([snapshot("intermediate")], streaming=True)
        result = asyncio.run(collect(runner))
        self.assertEqual([item.type for item in result], ["llm_result", "streaming_delta"])
        self.assertTrue(all(item.data["chain"].chain == ["answer"] for item in result))

    def test_tool_ending_turn_keeps_only_current_snapshot_without_reasoning(self):
        runner = Runner([snapshot(Reasoning("private"), "accepted")], final=None)
        result = asyncio.run(collect(runner))
        self.assertEqual(result[0].data["chain"].chain, ["accepted"])

    def test_previous_step_is_not_reused_when_terminal_step_is_empty(self):
        runner = Runner([snapshot("previous")], final=None)
        runner.finished = False
        self.assertEqual(asyncio.run(collect(runner)), [])
        runner.finished = True
        runner.events = []
        self.assertEqual(asyncio.run(collect(runner)), [])

    def test_unmarked_requests_pass_through(self):
        events = [SimpleNamespace(type="text.delta"), snapshot("original")]
        self.assertEqual(asyncio.run(collect(Runner(events, enabled=False))), events)

    def test_direct_tool_output_and_control_events_pass_through(self):
        direct = Response("tool_call_result", {"chain": Chain(["image"], "tool_direct_result")})
        ready = SimpleNamespace(type="output.ready")
        control = SimpleNamespace(type="request.finished")
        result = asyncio.run(collect(Runner([direct, ready, control], final=None)))
        self.assertEqual(result, [direct, ready, control])

    def test_failed_native_message_is_not_hidden(self):
        failed = snapshot("provider failed", status="failed")
        self.assertEqual(asyncio.run(collect(Runner([failed], final=None))), [failed])

    def test_aborted_request_does_not_send_a_final_snapshot(self):
        runner = Runner([snapshot("cancelled partial")])
        runner.aborted = True
        self.assertEqual(asyncio.run(collect(runner)), [])

    def test_cancelled_native_snapshot_does_not_replay_partial_text(self):
        runner = Runner([snapshot("cancelled partial", status="cancelled")])
        runner.aborted = True
        self.assertEqual(asyncio.run(collect(runner)), [])

    def test_legacy_lane_remains_supported(self):
        middle = Response("llm_result", {"chain": Chain(["intermediate"])})
        result = asyncio.run(collect(Runner([middle])))
        self.assertEqual(result[0].data["chain"].chain, ["answer"])


if __name__ == "__main__":
    unittest.main()
