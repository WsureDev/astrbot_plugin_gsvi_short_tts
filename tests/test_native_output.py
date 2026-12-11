"""Exercise typed 4.30 output and the retained 4.28 output lane offline."""

from __future__ import annotations

import ast
import asyncio
import copy
import importlib.util
import os
import sys
import unittest
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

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


@dataclass
class Plain:
    text: str


@dataclass
class NativeMessage:
    content: tuple
    message_id: str
    status: str = "completed"
    type: str = "message.completed"

    def model_copy(self, *, update=None, deep=False):
        result = copy.copy(self)
        if deep:
            result = copy.deepcopy(self)
        for key, value in (update or {}).items():
            setattr(result, key, value)
        return result


def native_sdk():
    source = os.environ.get("ASTRBOT_SOURCE")
    if not source:
        return None
    root = Path(source) / "astrbot/core/agent"
    if not (root / "events.py").exists():
        return None
    package = ModuleType("native_output_contract")
    package.__path__ = [str(root)]
    sys.modules[package.__name__] = package
    loaded = {}
    for name in ("output", "events"):
        spec = importlib.util.spec_from_file_location(
            package.__name__ + "." + name, root / (name + ".py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        loaded[name] = module
    return SimpleNamespace(root=root, **loaded)


SDK = native_sdk()
if SDK is not None:
    NativeMessage = SDK.events.MessageCompleted
    Plain = SDK.output.PlainOutput
    Reasoning = SDK.output.ReasoningOutput


class State(Enum):
    DONE = "done"


class Runner:
    @classmethod
    def __class_getitem__(cls, item):
        return cls

    def __init__(
        self, events, *, final="answer", streaming=False, enabled=True, native=False
    ):
        self.events = events
        self._message_id = "native-message"
        if native:
            self._native_step = lambda: None
        self.streaming = streaming
        self.req = object()
        self.extra = {}
        self.event = SimpleNamespace(
            get_extra=self.extra.get, set_extra=self.extra.__setitem__
        )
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
        "astrbot.core.agent.response": {
            "AgentResponse": Response,
            "AgentResponseData": dict,
        },
        "astrbot.core.agent.runners.base": {"AgentState": State},
        "astrbot.core.agent.runners.tool_loop_agent_runner": {
            "ToolLoopAgentRunner": Runner
        },
        "astrbot.core.astr_agent_context": {"AstrAgentContext": object},
        "astrbot.core.message.message_event_result": {"MessageChain": Chain},
        "astrbot.core.provider.entities": {"ProviderRequest": object},
        "astrbot.core.agent.output": {"ReasoningOutput": Reasoning},
        "astrbot.core.agent.events": {"MessageCompleted": NativeMessage},
        "astrbot.core.agent_output_content": {
            "chain_from_content": lambda content: Chain(part.text for part in content),
            "content_from_chain": lambda chain: tuple(
                Plain(text=part) for part in chain.chain
            ),
        },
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
    spec = importlib.util.spec_from_file_location(
        package.__name__ + ".gate", ROOT / filename
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module, modules


GATE, MODULES = load_gate()


def snapshot(*content, status="completed"):
    return NativeMessage(
        message_id="message-id",
        content=tuple(
            Plain(text=part) if isinstance(part, str) else part for part in content
        ),
        status=status,
    )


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
        events = [
            SimpleNamespace(type=kind)
            for kind in (
                "text.delta",
                "reasoning.delta",
                "tool.started",
                "tool.finished",
                "tool.rejected",
            )
        ]
        runner = Runner([*events, snapshot("intermediate")])
        result = asyncio.run(collect(runner))
        self.assertEqual([item.type for item in result], ["message.completed"])
        self.assertEqual([part.text for part in result[0].content], ["answer"])
        self.assertEqual(result[0].message_id, "message-id")

    def test_streaming_keeps_one_native_terminal_message(self):
        runner = Runner([snapshot("intermediate")], streaming=True)
        result = asyncio.run(collect(runner))
        self.assertEqual([item.type for item in result], ["message.completed"])
        self.assertEqual([part.text for part in result[0].content], ["answer"])

    def test_tool_ending_turn_keeps_only_current_snapshot_without_reasoning(self):
        runner = Runner([snapshot(Reasoning(text="private"), "accepted")], final=None)
        result = asyncio.run(collect(runner))
        self.assertEqual([part.text for part in result[0].content], ["accepted"])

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
        direct = Response(
            "tool_call_result", {"chain": Chain(["image"], "tool_direct_result")}
        )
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

    def test_native_runner_never_reemits_a_legacy_wrapper_result(self):
        middle = Response("llm_result", {"chain": Chain(["intermediate"])})
        result = asyncio.run(collect(Runner([middle], native=True)))
        self.assertEqual([item.type for item in result], ["message.completed"])
        self.assertEqual(result[0].message_id, "native-message")

    @unittest.skipUnless(
        SDK is not None, "set ASTRBOT_SOURCE for the native turn consumer"
    )
    def test_real_agent_turn_consumer_accepts_nested_wrappers(self):
        second = type(self.gate)()
        second.install()
        try:
            result = asyncio.run(collect(Runner([snapshot("middle")], native=True)))
        finally:
            second.uninstall()
        self.assertEqual(len(result), 1)
        tree = ast.parse((SDK.root / "runtime.py").read_text())
        cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "AgentTurn"
        )
        cls.bases = []
        cls.body = [node for node in cls.body if getattr(node, "name", None) == "emit"]
        module = ast.Module(
            body=[*ast.parse("from __future__ import annotations").body, cls],
            type_ignores=[],
        )
        namespace = {
            "RuntimeEvent": SDK.events.RuntimeEvent,
            "AgentSessionRef": SDK.events.AgentSessionRef,
            "uuid4": uuid4,
            "datetime": datetime,
            "UTC": UTC,
        }
        exec(
            compile(ast.fix_missing_locations(module), "native-runtime.py", "exec"),
            namespace,
        )
        turn = namespace["AgentTurn"]()
        turn._events = []
        turn._changed = asyncio.Event()
        turn.session = SimpleNamespace(runtime_name="main", id="session")
        turn.id = "turn"
        for payload in result:
            turn.emit(payload)
        self.assertEqual(turn._events[0].payload.message_id, "message-id")


if __name__ == "__main__":
    unittest.main()
