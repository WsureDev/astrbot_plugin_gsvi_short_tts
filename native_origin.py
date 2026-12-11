"""Bind native model presentation to its consumer without trusting unrelated sends."""

from __future__ import annotations

import importlib
import inspect
import sys
from contextlib import aclosing
from functools import wraps

from astrbot.core.message.message_event_result import ResultContentType

from .origins import (
    REQUEST_ORIGIN_KEY,
    RequestOrigin,
    agent_origin,
    event_skip_reason,
    mark_request_origin,
)

MODULES = (
    "astrbot.core.agent_output",
    "astrbot.core.pipeline.process_stage.method.agent_sub_stages.internal",
)


class NativeReplyOrigin:
    def __init__(self):
        self.active = False
        self.wrappers = []
        self.codes = set()

    @staticmethod
    def mark(event):
        if (
            event is None
            or event_skip_reason(event) is not None
            or (
                not isinstance(event.get_extra(REQUEST_ORIGIN_KEY), RequestOrigin)
                and event.get_extra("astrbot_plugin_gsvi_short_tts.policy") is None
            )
        ):
            return None
        mark_request_origin(event)
        return agent_origin(event)

    def install(self):
        if self.active:
            return
        try:
            module = importlib.import_module(MODULES[0])
        except ModuleNotFoundError as error:
            if error.name not in {"astrbot", "astrbot.core", MODULES[0]}:
                raise
            return
        original = getattr(module, "present_turn", None)
        if not inspect.isasyncgenfunction(original):
            return
        base = inspect.unwrap(original)
        self.active = True
        self.codes.add(base.__code__)
        for name in MODULES:
            target = sys.modules.get(name)
            candidate = getattr(target, "present_turn", None)
            if candidate is None or inspect.unwrap(candidate) is not base:
                continue
            wrapped = self.wrap(candidate)
            self.wrappers.append((candidate, wrapped))
            self.codes.update((candidate.__code__, wrapped.__code__))
            target.present_turn = wrapped

    def wrap(self, original):
        @wraps(original)
        async def presented(turn, *args, **kwargs):
            async with aclosing(original(turn, *args, **kwargs)) as chains:
                async for chain in chains:
                    if self.active and chain is not None:
                        self.mark(turn.input.event)
                    yield chain

        return presented

    def stream_source(self, event):
        result = event.get_result()
        if (
            not self.active
            or result is None
            or result.result_content_type != ResultContentType.STREAMING_RESULT
        ):
            return None
        stream = result.async_stream
        if getattr(stream, "ag_code", None) not in self.codes:
            return None
        frame = getattr(stream, "ag_frame", None)
        turn = frame.f_locals.get("turn") if frame is not None else None
        if getattr(getattr(turn, "input", None), "event", None) is not event:
            return None
        return self.mark(event)

    def uninstall(self):
        self.active = False
        for name in MODULES:
            module = sys.modules.get(name)
            current = getattr(module, "present_turn", None)
            for original, wrapper in self.wrappers:
                if current is wrapper:
                    module.present_turn = original
                    break
        self.wrappers.clear()
        self.codes.clear()
