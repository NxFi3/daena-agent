"""Worker threads never touch Qt widgets; the UI owns all rendering."""

from __future__ import annotations

from copy import deepcopy
from threading import Event
from PySide6.QtCore import QThread, Signal
from src.agent.agent import Agent
from src.models.ContextEvent import ContextEvent, ContextRole, ContextType
from src.studio.blueprint import execute


class RuntimeWorker(QThread):
    event = Signal(dict)
    ready = Signal(object)
    result = Signal(dict)

    def __init__(
        self,
        config,
        prompt,
        *,
        agent=None,
        session_id=None,
        blueprint=None,
        input_context=None,
        runtime_instructions=None,
        image_paths=None,
        selected_tools=None,
        parent=None,
    ):
        super().__init__(parent)
        self.config, self.prompt = deepcopy(config), prompt
        self.agent, self.session_id, self.blueprint = agent, session_id, blueprint
        self.input_context = deepcopy(input_context)
        self.runtime_instructions = dict(runtime_instructions or {})
        self.image_paths = list(image_paths or [])
        self.selected_tools = list(selected_tools or [])
        self.stop = Event()

    def run(self):
        try:
            if self.blueprint is not None:
                result = execute(
                    self.blueprint, self.config, self.stop, self.event.emit
                )
                self.result.emit(
                    {
                        "text": "Automation completed"
                        if result["completed"]
                        else "Automation stopped",
                        "metrics": result,
                    }
                )
                return
            if self.agent is None:
                self.agent = Agent(self.config)
            if self.session_id is not None:
                self.agent.session_id = self.session_id
                self.agent.loop.session_id = self.session_id
            set_instruction = getattr(self.agent, "set_runtime_instruction", None)
            if callable(set_instruction):
                for key, text in self.runtime_instructions.items():
                    set_instruction(key, text)
            self.ready.emit(self.agent)
            content = self.prompt
            if self.input_context:
                from src.voice.observations import observation_context

                content += observation_context(self.input_context)
            event = ContextEvent(
                role=ContextRole.USER,
                type=ContextType.MESSAGE,
                content=content,
                metadata=(
                    {"image_paths": self.image_paths} if self.image_paths else {}
                ),
            )
            act_options = {
                "stop_event": self.stop,
                "on_event": self.event.emit,
            }
            # Keep compatibility with injected test agents/workers when no
            # explicit tool has been selected in the composer.
            if self.selected_tools:
                act_options["selected_tools"] = self.selected_tools
            result = self.agent.act(event, **act_options)
            self.result.emit(
                {"text": result.response, "metrics": self.agent.last_run_metrics}
            )
        except Exception as exc:
            self.result.emit(
                {
                    "text": f"{type(exc).__name__}: {exc}",
                    "metrics": {"completed": False, "stop_reason": str(exc)},
                }
            )
