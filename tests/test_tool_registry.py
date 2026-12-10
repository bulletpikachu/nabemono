import unittest
from types import SimpleNamespace

from src import response
from src.tool_registry import ToolRegistry, ToolSpec, ToolValidationError
from src.tools import available_functions, registry


class ToolRegistryUnitTests(unittest.IsolatedAsyncioTestCase):
    async def test_decorator_registers_spec_handler_and_flags(self):
        reg = ToolRegistry()

        @reg.tool(
            description="Echo text",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            committing=True,
            autonomy_allowed=False,
        )
        async def echo(original_message, text):
            return f"echo:{text}"

        @reg.tool(
            description="Describe image",
            autonomy_allowed=True,
            exclude_in_native_vision=True,
        )
        async def look(original_message):
            return "seen"

        self.assertEqual(["echo", "look"], reg.names())
        self.assertEqual(frozenset({"echo"}), reg.committing_names())
        self.assertTrue(reg.is_committing("echo"))
        self.assertFalse(reg.is_committing("look"))
        self.assertEqual(frozenset({"look"}), reg.default_autonomy_allowed_names())
        self.assertEqual(frozenset({"look"}), reg.native_excluded_names())

        all_defs = reg.definitions()
        self.assertEqual(["echo", "look"], [d["function"]["name"] for d in all_defs])
        self.assertEqual("function", all_defs[0]["type"])
        self.assertEqual(["text"], all_defs[0]["function"]["parameters"]["required"])

        native_defs = reg.definitions(native_vision=True)
        self.assertEqual(["echo"], [d["function"]["name"] for d in native_defs])

        limited_defs = reg.definitions(allowed={"look"})
        self.assertEqual(["look"], [d["function"]["name"] for d in limited_defs])

        all_decls = reg.gemini_declarations()
        self.assertEqual(["echo", "look"], [d.name for d in all_decls])
        self.assertEqual(["text"], all_decls[0].parameters_json_schema["required"])
        self.assertEqual("echo", reg.get("echo").to_gemini_declaration().name)

        native_decls = reg.gemini_declarations(native_vision=True)
        self.assertEqual(["echo"], [d.name for d in native_decls])

        limited_decls = reg.gemini_declarations(allowed={"look"})
        self.assertEqual(["look"], [d.name for d in limited_decls])

        result = await reg.execute(
            None, SimpleNamespace(name="echo", arguments={"text": "hi"})
        )
        self.assertEqual("echo:hi", result)

        with self.assertRaises(KeyError):
            await reg.execute(None, SimpleNamespace(name="missing", arguments={}))

    async def test_argument_validation_enforces_schema(self):
        reg = ToolRegistry()

        @reg.tool(
            description="Test validation",
            parameters={
                "type": "object",
                "properties": {
                    "count": {"type": "integer", "minimum": 1, "maximum": 10},
                    "mode": {"type": "string", "enum": ["a", "b"]},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["count"],
            },
        )
        async def sample(original_message, count, mode="a", tags=None):
            return f"{count}:{mode}:{tags}"

        # Missing required
        with self.assertRaisesRegex(ToolValidationError, "missing required"):
            await reg.execute(None, SimpleNamespace(name="sample", arguments={}))
        # Unknown parameter
        with self.assertRaisesRegex(ToolValidationError, "unknown parameter"):
            await reg.execute(None, SimpleNamespace(name="sample", arguments={"count": 2, "extra": 1}))
        # Bool rejected as integer
        with self.assertRaisesRegex(ToolValidationError, "must be an integer"):
            await reg.execute(None, SimpleNamespace(name="sample", arguments={"count": True}))
        # Out of range
        with self.assertRaisesRegex(ToolValidationError, ">= 1"):
            await reg.execute(None, SimpleNamespace(name="sample", arguments={"count": 0}))
        # Bad enum
        with self.assertRaisesRegex(ToolValidationError, "must be one of"):
            await reg.execute(None, SimpleNamespace(name="sample", arguments={"count": 2, "mode": "z"}))
        # Bad array element type
        with self.assertRaisesRegex(ToolValidationError, "must be a string"):
            await reg.execute(None, SimpleNamespace(name="sample", arguments={"count": 2, "tags": [123]}))
        # Valid call (including float-encoded integer)
        out = await reg.execute(
            None,
            SimpleNamespace(name="sample", arguments={"count": 3.0, "mode": "b", "tags": ["ok"]}),
        )
        self.assertEqual("3:b:['ok']", out)

    def test_committing_check_supports_per_call_policy(self):
        reg = ToolRegistry()

        @reg.tool(
            description="Dynamic commit",
            parameters={"type": "object", "properties": {"action": {"type": "string"}}},
            committing_check=lambda args: args.get("action") != "list",
        )
        async def items(original_message, action="list"):
            return action

        self.assertIn("items", reg.committing_names())
        self.assertFalse(reg.is_committing("items", {"action": "list"}))
        self.assertTrue(reg.is_committing("items", {"action": "create"}))

    def test_validation_rejects_duplicates_and_bad_specs(self):
        reg = ToolRegistry()

        async def noop(msg):
            return "ok"

        reg.register(ToolSpec(name="ping", description="Ping", handler=noop))

        with self.assertRaises(ValueError):
            reg.register(ToolSpec(name="ping", description="Duplicate", handler=noop))
        with self.assertRaises(ValueError):
            reg.register(ToolSpec(name="", description="Empty", handler=noop))
        with self.assertRaises(ValueError):
            reg.register(ToolSpec(name="nodesc", description="   ", handler=noop))
        with self.assertRaises(ValueError):
            reg.register(
                ToolSpec(
                    name="badparams",
                    description="Bad params",
                    handler=noop,
                    parameters={"type": "array"},
                )
            )


class BuiltinToolRegistrationTests(unittest.TestCase):
    def test_all_builtin_tools_are_registered_with_expected_policies(self):
        expected_all = {
            "reminders",
            "canvas_upcoming",
            "canvas_search",
            "interim_message",
            "read_channel_history",
            "search_discord",
            "get_discord_context",
            "send_file",
            "read_attachment",
            "web_search",
            "visit_page",
            "persona_search",
            "inspect_image",
            "calculate",
            "iou_balance",
            "iou_history",
            "iou_propose",
        }
        self.assertEqual(expected_all, set(registry.names()))
        self.assertEqual(expected_all, set(available_functions.keys()))

        self.assertEqual(
            frozenset({"reminders", "send_file"}),
            response.COMMITTING_TOOLS,
        )
        self.assertFalse(registry.is_committing("reminders", {"action": "list"}))
        self.assertTrue(registry.is_committing("reminders", {"action": "create"}))
        self.assertFalse(registry.is_committing("interim_message", {"message": "hi"}))

        self.assertEqual(
            frozenset({"inspect_image"}),
            response.NATIVE_MODE_EXCLUDED_TOOLS,
        )
        expected_autonomy = frozenset(
            {
                "web_search",
                "visit_page",
                "persona_search",
                "read_channel_history",
                "search_discord",
                "get_discord_context",
                "inspect_image",
                "read_attachment",
                "calculate",
            }
        )
        self.assertEqual(expected_autonomy, registry.default_autonomy_allowed_names())
        self.assertEqual(expected_autonomy, response.AUTONOMY_ALLOWED_TOOLS)

    def test_response_policy_sets_are_dynamic_views(self):
        # Verify dynamic view reflects live registry without re-importing response.py
        self.assertIsInstance(response.COMMITTING_TOOLS, response._RegistrySetView)
        self.assertIsInstance(response.AUTONOMY_ALLOWED_TOOLS, response._RegistrySetView)
        self.assertIsInstance(response.NATIVE_MODE_EXCLUDED_TOOLS, response._RegistrySetView)


if __name__ == "__main__":
    unittest.main()
