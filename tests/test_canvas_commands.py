import unittest

import discord
from discord.ext import commands

from src.canvas.commands import register_canvas_commands
from src.tools import available_functions, registry


class CanvasCommandRegistrationTests(unittest.TestCase):
    def test_registers_canvas_command_group(self):
        bot = commands.Bot(command_prefix="!", intents=discord.Intents.none())

        group = register_canvas_commands(bot)

        self.assertEqual(
            {"configure", "connect", "disconnect", "status", "upcoming"},
            {command.name for command in group.commands},
        )
        connect = group.get_command("connect")
        self.assertEqual([], connect.parameters)
        self.assertIs(bot.tree.get_command("canvas"), group)

    def test_registers_requester_scoped_llm_tool(self):
        self.assertIn("canvas_upcoming", available_functions)
        canvas_spec = registry.get("canvas_upcoming")
        self.assertIsNotNone(canvas_spec)
        self.assertEqual(30, canvas_spec.parameters["properties"]["days"]["maximum"])


if __name__ == "__main__":
    unittest.main()

