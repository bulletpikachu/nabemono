import unittest
from types import SimpleNamespace

from src import response
from src.tool_registry import ToolRegistry, ToolSpec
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

        result = await reg.execute(
            None, SimpleNamespace(name="echo", arguments={"text": "hi"})
        )
        self.assertEqual("echo:hi", result)

        with self.assertRaises(KeyError):
            await reg.execute(None, SimpleNamespace(name="missing", arguments={}))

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
            "reminder",
            "list_reminders",
            "cancel_reminder",
            "canvas_upcoming",
            "interim_message",
            "read_channel_history",
            "send_file",
            "web_search",
            "visit_page",
            "persona_search",
            "inspect_image",
        }
        self.assertEqual(expected_all, set(registry.names()))
        self.assertEqual(expected_all, set(available_functions.keys()))

        self.assertEqual(
            frozenset({"interim_message", "reminder", "cancel_reminder", "send_file"}),
            response.COMMITTING_TOOLS,
        )
        self.assertEqual(
            frozenset({"inspect_image"}),
            response.NATIVE_MODE_EXCLUDED_TOOLS,
        )
        self.assertEqual(
            frozenset(
                {
                    "web_search",
                    "visit_page",
                    "persona_search",
                    "read_channel_history",
                    "inspect_image",
                }
            ),
            registry.default_autonomy_allowed_names(),
        )


if __name__ == "__main__":
    unittest.main()
