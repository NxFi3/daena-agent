"""Direct composer tool selection and mention routing regressions."""

from src.studio.mentions import extract_tool_mentions
from src.tools.ToolManager import ToolManager


def test_browser_use_mention_is_parsed_as_a_direct_selection():
    text, names = extract_tool_mentions(
        "@browser use Open the page https://example.com",
        {"browser_use", "web_search"},
    )
    assert text == "Open the page https://example.com"
    assert names == ["browser_use"]


def test_exact_tool_name_and_unknown_mentions_are_safe():
    text, names = extract_tool_mentions(
        "@web_search search for the docs and keep @mystery",
        {"web_search"},
    )
    assert text == "search for the docs and keep @mystery"
    assert names == ["web_search"]


def test_tool_picker_selection_bypasses_tool_search_for_the_turn():
    manager = ToolManager({
        "security": {
            "allow_network_tools": True,
            "allowed_tools": ["read_file", "write_file", "edit_file", "browser_use", "web_search", "tool_search",
                              "command_exec", "apply_patch", "make_directory",
                              "process_poll", "process_write", "process_stop",
                              "plan", "subagent", "skill_list", "skill_read"],
        }
    })
    previous = manager.activate_tools(["browser_use"])
    try:
        names = {
            item["function"]["name"] for item in manager.get_model_tools()
        }
        assert "browser_use" in names
        assert "tool_search" not in names
        assert {"write_file", "edit_file"}.issubset(names)
        reduced = {
            item["function"]["name"]
            for item in manager.get_model_tools(schema_token_budget=1500)
        }
        assert "browser_use" in reduced
        assert "tool_search" not in reduced
        assert len(reduced) < len(names)
    finally:
        manager.restore_tool_selection(previous)
        manager.close()



def test_agent_act_forwards_picked_tool_without_discovery(tmp_path):
    from src.agent.agent import Agent
    from src.models.ContextEvent import ContextEvent, ContextRole, ContextType
    from src.models.LLMResult import LLMResult
    from src.studio.state import default_config

    class CaptureModel:
        model = None

        def __init__(self):
            self.tool_names = []

        def generate(self, messages, tools=None, **kwargs):
            self.tool_names = [item["function"]["name"] for item in (tools or [])]
            return LLMResult("Used the selected browser tool.", {}, [], None, 1)

    config = default_config()
    config.setdefault("workspace", {})["directory"] = str(tmp_path)
    config.setdefault("memory", {})["database"] = str(tmp_path / "memory.sqlite3")
    model = CaptureModel()
    agent = Agent(config, llm=model)
    try:
        result = agent.act(
            ContextEvent(
                role=ContextRole.USER,
                type=ContextType.MESSAGE,
                content="Open the requested page.",
            ),
            selected_tools=["browser_use"],
        )
        assert "Used the selected browser tool." in result.response
        assert "browser_use" in model.tool_names
        assert "tool_search" not in model.tool_names
        # The direct selection is scoped to one run and then restored.
        assert "tool_search" in {
            item["function"]["name"] for item in agent.loop.tool.get_model_tools()
        }
    finally:
        agent.close()



def test_mcp_alias_mention_resolves_to_server_namespace():
    text, names = extract_tool_mentions(
        "@local_docs read the project docs",
        {"mcp_local_docs_*"},
        aliases={"local_docs": "mcp_local_docs_*"},
    )
    assert text == "read the project docs"
    assert names == ["mcp_local_docs_*"]
