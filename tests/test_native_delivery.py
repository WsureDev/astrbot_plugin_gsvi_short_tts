"""Execute Core's native presenter and response stage across separate tasks."""

import ast
import asyncio
import importlib.util
import logging
import os
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import test_native_output as native
import test_presentation as presentation


@unittest.skipUnless(
    native.SDK is not None, "set ASTRBOT_SOURCE for native presentation"
)
class NativeDeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        path = Path(os.environ["ASTRBOT_SOURCE"]) / "astrbot/core/agent_output.py"
        tree = ast.parse(path.read_text())
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "present_turn"
        )
        module = ModuleType("astrbot.core.agent_output")
        module.__dict__.update(native.SDK.events.__dict__)
        module.__dict__.update(native.SDK.output.__dict__)
        module.__name__ = "astrbot.core.agent_output"
        module.MessageChain = presentation.MessageChain
        module.chain_from_content = lambda content: presentation.MessageChain(
            [presentation.Plain(part.text) for part in content]
        )
        compiled = ast.Module(
            body=[*ast.parse("from __future__ import annotations").body, function],
            type_ignores=[],
        )
        exec(
            compile(ast.fix_missing_locations(compiled), str(path), "exec"),
            module.__dict__,
        )
        self.original = module.present_turn
        self.alias = ModuleType(
            "astrbot.core.pipeline.process_stage.method.agent_sub_stages.internal"
        )
        self.alias.present_turn = self.original
        self.module = module
        root = ModuleType("astrbot")
        root.logger = logging.getLogger("native-delivery-test")
        inputs = ModuleType("astrbot.core.agent.input")
        inputs.InputComponent = object
        self.modules = patch.dict(
            sys.modules,
            {
                "astrbot": root,
                "astrbot.core.agent.input": inputs,
                "astrbot.core.agent_output": module,
                self.alias.__name__: self.alias,
            },
        )
        self.modules.start()
        runtime_path = (
            Path(os.environ["ASTRBOT_SOURCE"]) / "astrbot/core/agent/runtime.py"
        )
        spec = importlib.util.spec_from_file_location(
            "native_output_contract.runtime", runtime_path
        )
        self.runtime = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.runtime
        spec.loader.exec_module(self.runtime)
        self.fixture = presentation.PresentationTests(methodName="runTest")
        await self.fixture.asyncSetUp()

    async def asyncTearDown(self):
        await self.fixture.asyncTearDown()
        self.modules.stop()

    async def event(self, *, marked=True):
        event = presentation.PlatformEvent(self.fixture.context, None)
        event.test_request_hook = marked
        return event

    async def turn(self, event, *, wait=True):
        events = native.SDK.events
        content = (native.SDK.output.PlainOutput(text="这是短回复。"),)
        result = events.TurnResult(status=events.TurnStatus.COMPLETED, content=content)

        class Session(self.runtime.AgentSession):
            async def history(self, **kwargs):
                return []

            async def execute_turn(self, turn):
                gate = getattr(event, "test_generation_gate", None)
                if gate is not None:
                    await gate.wait()
                if event.test_request_hook:
                    presentation.ORIGINS.mark_request_origin(event)
                turn.emit(
                    events.MessageCompleted(message_id="message", content=content)
                )
                return result

        session = Session("test-session", event.unified_msg_origin)
        turn = await session.run_turn(
            self.runtime.AgentInput(event, self.runtime.AgentPermissions())
        )
        if wait:
            await turn.result()
        if wait and event.test_request_hook:
            origin = event.get_extra(presentation.ORIGINS.REQUEST_ORIGIN_KEY)
            self.assertNotIn(asyncio.current_task(), origin.tasks)
        return turn

    async def respond(self, event, *, notice=False):
        turn = await self.turn(event)
        async for chain in self.alias.present_turn(turn, streaming=False):
            event.result = chain
            if notice:
                await event.send(
                    presentation.MessageChain([presentation.Plain("插件通知")])
                )
            await self.fixture.respond(event)

    async def test_native_reply_from_another_execution_task_becomes_one_audio(self):
        await self.respond(await self.event())
        self.assertEqual(self.fixture.syntheses, ["这是短回复。"])
        self.assertIsInstance(
            self.fixture.context.platform.sent[0].chain[0], presentation.Record
        )

    async def test_disabled_bridge_reproduces_missing_native_origin(self):
        self.fixture.outgoing.native_origin.uninstall()
        await self.respond(await self.event())
        self.assertEqual(self.fixture.syntheses, [])
        self.assertIsInstance(
            self.fixture.context.platform.sent[0].chain[0], presentation.Plain
        )

    async def test_native_stream_is_bound_before_its_first_chunk(self):
        event = await self.event()
        event.result = presentation.MessageChain()
        event.result.result_content_type = (
            presentation.ResultContentType.STREAMING_RESULT
        )
        event.result.async_stream = self.alias.present_turn(
            await self.turn(event), streaming=True
        )
        await self.fixture.respond(event)
        self.assertEqual(self.fixture.syntheses, ["这是短回复。"])
        self.assertEqual(len(self.fixture.context.platform.sent), 1)
        self.assertIsInstance(
            self.fixture.context.platform.sent[0].chain[0], presentation.Record
        )

    async def test_plugin_notification_on_the_same_event_stays_text(self):
        await self.respond(await self.event(), notice=True)
        sent = self.fixture.context.platform.sent
        self.assertEqual(sent[0].get_plain_text(), "插件通知")
        self.assertIsInstance(sent[0].chain[0], presentation.Plain)
        self.assertIsInstance(sent[1].chain[0], presentation.Record)
        self.assertEqual(self.fixture.syntheses, ["这是短回复。"])

    async def test_unmarked_native_input_is_not_claimed_as_plugin_output(self):
        await self.respond(await self.event(marked=False))
        self.assertEqual(self.fixture.syntheses, [])

    async def test_stream_from_another_event_is_not_claimed(self):
        owner = await self.event()
        target = await self.event()
        stream = self.alias.present_turn(await self.turn(owner), streaming=True)
        target.result = presentation.MessageChain()
        target.result.result_content_type = (
            presentation.ResultContentType.STREAMING_RESULT
        )
        target.result.async_stream = stream
        try:
            self.assertIsNone(self.fixture.outgoing.native_origin.stream_source(target))
        finally:
            await stream.aclose()

    async def test_native_stream_with_prepared_policy_does_not_wait_for_request_hook(
        self,
    ):
        event = await self.event(marked=False)
        event.set_extra("astrbot_plugin_gsvi_short_tts.policy", self.fixture.policy)
        event.result = presentation.MessageChain()
        event.result.result_content_type = (
            presentation.ResultContentType.STREAMING_RESULT
        )
        event.result.async_stream = self.alias.present_turn(
            await self.turn(event), streaming=True
        )
        await self.fixture.respond(event)
        self.assertEqual(self.fixture.syntheses, ["这是短回复。"])

    async def test_queued_native_stream_is_claimed_before_producer_marks_request(self):
        event = await self.event()
        event.test_generation_gate = asyncio.Event()
        event.set_extra("astrbot_plugin_gsvi_short_tts.policy", self.fixture.policy)
        turn = await self.turn(event, wait=False)
        self.assertIsNone(event.get_extra(presentation.ORIGINS.REQUEST_ORIGIN_KEY))
        event.result = presentation.MessageChain()
        event.result.result_content_type = (
            presentation.ResultContentType.STREAMING_RESULT
        )
        event.result.async_stream = self.alias.present_turn(turn, streaming=True)
        asyncio.get_running_loop().call_soon(event.test_generation_gate.set)
        await self.fixture.respond(event)
        self.assertEqual(self.fixture.syntheses, ["这是短回复。"])

    async def test_uninstall_restores_alias_imported_after_installation(self):
        self.fixture.outgoing.native_origin.uninstall()
        del sys.modules[self.alias.__name__]
        self.fixture.outgoing.native_origin.install()
        self.alias.present_turn = self.module.present_turn
        sys.modules[self.alias.__name__] = self.alias
        self.fixture.outgoing.native_origin.uninstall()
        self.assertIs(self.alias.present_turn, self.original)
        self.assertIs(self.module.present_turn, self.original)
