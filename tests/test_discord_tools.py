import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.message_index import MessageIndexStore
from src.tools import execute_tool_call


def make_member(
    user_id: int,
    name: str,
    *,
    display_name: str | None = None,
    global_name: str | None = None,
    bot: bool = False,
    status: str = "online",
    activities=None,
    voice=None,
):
    return SimpleNamespace(
        id=user_id,
        name=name,
        display_name=display_name or name,
        global_name=global_name or name,
        bot=bot,
        status=SimpleNamespace(name=status),
        activities=activities or [],
        voice=voice,
    )


def make_channel(
    channel_id: int,
    name: str,
    *,
    guild=None,
    ch_type: str = "text",
    topic: str | None = None,
    category_name: str | None = None,
    parent=None,
    allowed_user_ids: set[int] | None = None,
    readable_user_ids: set[int] | None = None,
    members=None,
    messages=None,
):
    view_set = allowed_user_ids if allowed_user_ids is not None else {100, 999}
    read_set = readable_user_ids if readable_user_ids is not None else view_set
    history_calls = []

    def permissions_for(member):
        uid = getattr(member, "id", None)
        return SimpleNamespace(
            view_channel=uid in view_set,
            read_message_history=uid in read_set,
        )

    def history(**kwargs):
        history_calls.append(kwargs)

        async def iterator():
            for msg in messages or []:
                yield msg

        return iterator()

    return SimpleNamespace(
        id=channel_id,
        name=name,
        guild=guild,
        type=SimpleNamespace(name=ch_type),
        topic=topic,
        category=SimpleNamespace(name=category_name) if category_name else None,
        parent=parent,
        parent_id=parent.id if parent else None,
        nsfw=False,
        members=members or [],
        member_count=len(members or []),
        permissions_for=permissions_for,
        history=history,
        history_calls=history_calls,
    )


def make_msg(
    message_id: int,
    content: str,
    *,
    guild,
    channel,
    author,
    created_at: datetime | None = None,
    edited_at: datetime | None = None,
    pinned: bool = False,
    attachments=None,
    embeds=None,
    mentions=None,
):
    return SimpleNamespace(
        id=message_id,
        content=content,
        guild=guild,
        channel=channel,
        author=author,
        created_at=created_at or datetime(2026, 5, 1, 12, 0, message_id % 60, tzinfo=timezone.utc),
        edited_at=edited_at,
        pinned=pinned,
        reference=None,
        attachments=attachments or [],
        embeds=embeds or [],
        mentions=mentions or [],
    )


class SearchDiscordToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = MessageIndexStore(Path(self.temp_dir.name) / "index.sqlite3")

        self.alice = make_member(100, "alice", display_name="Ali")
        self.bob = make_member(200, "bob", display_name="Bobby")
        self.bot = make_member(999, "nabemono", bot=True)

        self.guild = SimpleNamespace(
            id=1,
            name="Hotpot HQ",
            member_count=3,
            me=self.bot,
            members=[self.alice, self.bob, self.bot],
            text_channels=[],
            threads=[],
            voice_channels=[],
            stage_channels=[],
            forums=[],
            roles=[],
            emojis=[],
            stickers=[],
        )
        self.general = make_channel(
            10, "general", guild=self.guild, allowed_user_ids={100, 200, 999}
        )
        self.food = make_channel(
            20, "food-pics", guild=self.guild, allowed_user_ids={100, 200, 999}
        )
        self.mod_only = make_channel(
            99, "mod-secret", guild=self.guild, allowed_user_ids={999}
        )
        self.guild.text_channels = [self.general, self.food, self.mod_only]
        self.guild.get_member = lambda uid: {100: self.alice, 200: self.bob, 999: self.bot}.get(uid)
        self.guild.get_channel_or_thread = lambda cid: {
            10: self.general,
            20: self.food,
            99: self.mod_only,
        }.get(cid)

        # Seed index with accessible messages, edited & deleted messages, and a secret mod message
        m1 = make_msg(
            100000000000000001,
            "hey <@200> best ramen spot in town https://ramen.example",
            guild=self.guild,
            channel=self.food,
            author=self.alice,
            created_at=datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc),
            pinned=True,
            attachments=[
                SimpleNamespace(id=1, filename="ramen.jpg", content_type="image/jpeg", url="https://cdn/ramen.jpg")
            ],
            mentions=[self.bob],
        )
        m2_orig = make_msg(
            100000000000000002,
            "i hate spicy ramen",
            guild=self.guild,
            channel=self.general,
            author=self.bob,
            created_at=datetime(2026, 5, 1, 11, 0, tzinfo=timezone.utc),
        )
        m2_edit = make_msg(
            100000000000000002,
            "i love spicy ramen",
            guild=self.guild,
            channel=self.general,
            author=self.bob,
            created_at=datetime(2026, 5, 1, 11, 0, tzinfo=timezone.utc),
            edited_at=datetime(2026, 5, 1, 11, 5, tzinfo=timezone.utc),
        )
        m3_secret = make_msg(
            100000000000000003,
            "secret mod ramen budget",
            guild=self.guild,
            channel=self.mod_only,
            author=self.bot,
            created_at=datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc),
        )
        self.store.upsert_messages([m1, m2_orig, m3_secret])
        self.store.record_edit(m2_orig, m2_edit)
        self.store.mark_deleted(100000000000000002)

        self.trigger = make_msg(
            100000000000000010,
            "@nabemono search ramen",
            guild=self.guild,
            channel=self.general,
            author=self.alice,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    async def test_search_respects_permissions_and_shows_edits_and_deletes(self):
        with (
            patch("src.tools.discord.message_index", self.store),
            patch("builtins.print"),
        ):
            raw = await execute_tool_call(
                self.trigger,
                SimpleNamespace(name="search_discord", arguments={"query": "ramen"}),
            )

        payload = json.loads(raw)
        # Never leaks channel 99 (mod-secret)
        ids = [m["id"] for m in payload["messages"]]
        self.assertEqual([100000000000000002, 100000000000000001], ids)

        edited_deleted = payload["messages"][0]
        self.assertTrue(edited_deleted["edited"])
        self.assertTrue(edited_deleted["deleted"])
        self.assertEqual("i hate spicy ramen", edited_deleted["original_content"])
        self.assertEqual("i love spicy ramen", edited_deleted["content"])
        keys = list(edited_deleted.keys())
        self.assertLess(keys.index("original_content"), keys.index("content"))

    async def test_search_blocks_explicit_private_channel_without_leaking(self):
        with (
            patch("src.tools.discord.message_index", self.store),
            patch("builtins.print"),
        ):
            by_name = json.loads(
                await execute_tool_call(
                    self.trigger,
                    SimpleNamespace(
                        name="search_discord",
                        arguments={"query": "ramen", "channel": "#mod-secret"},
                    ),
                )
            )
            by_missing = json.loads(
                await execute_tool_call(
                    self.trigger,
                    SimpleNamespace(
                        name="search_discord",
                        arguments={"query": "ramen", "channel": "#does-not-exist"},
                    ),
                )
            )

        self.assertEqual(0, by_name["count"])
        self.assertIn("not found or you do not have permission", by_name["error"])
        self.assertIn("not found or you do not have permission", by_missing["error"])

    async def test_search_filters_channel_mentions_has_pinned_and_deleted(self):
        # Empty guild.members simulates disabled members intent: mentions still resolves via index!
        self.guild.members = []
        with (
            patch("src.tools.discord.message_index", self.store),
            patch("builtins.print"),
        ):
            res = json.loads(
                await execute_tool_call(
                    self.trigger,
                    SimpleNamespace(
                        name="search_discord",
                        arguments={
                            "channel": "#food-pics",
                            "mentions": "Bobby",
                            "has": ["image", "link"],
                            "pinned": True,
                            "deleted": False,
                        },
                    ),
                )
            )

        self.assertEqual(1, res["count"])
        self.assertEqual(100000000000000001, res["messages"][0]["id"])
        self.assertEqual("food-pics", res["channel"])

    async def test_search_in_dm_restricts_to_current_dm(self):
        dm_channel = SimpleNamespace(id=555, name="")
        dm_msg = make_msg(
            100000000000000020,
            "dm secret note",
            guild=None,
            channel=dm_channel,
            author=self.alice,
        )
        self.store.upsert_message(dm_msg)

        with (
            patch("src.tools.discord.message_index", self.store),
            patch("builtins.print"),
        ):
            dm_hits = json.loads(
                await execute_tool_call(
                    dm_msg,
                    SimpleNamespace(name="search_discord", arguments={"query": "secret"}),
                )
            )
            blocked = json.loads(
                await execute_tool_call(
                    dm_msg,
                    SimpleNamespace(
                        name="search_discord",
                        arguments={"query": "ramen", "channel": "general"},
                    ),
                )
            )

        self.assertEqual([100000000000000020], [m["id"] for m in dm_hits["messages"]])
        self.assertIn("error", blocked)


class UpgradedReadChannelHistoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.alice = make_member(100, "alice")
        self.bot = make_member(999, "nabemono", bot=True)
        self.guild = SimpleNamespace(
            id=1,
            name="Hotpot HQ",
            me=self.bot,
            text_channels=[],
            threads=[],
            voice_channels=[],
            stage_channels=[],
        )
        self.general = make_channel(10, "general", guild=self.guild, allowed_user_ids={100, 999})
        self.other_msgs = [
            make_msg(
                200000000000000003,
                "after target",
                guild=self.guild,
                channel=None,
                author=self.alice,
                created_at=datetime(2026, 5, 1, 12, 2, tzinfo=timezone.utc),
            ),
            make_msg(
                200000000000000001,
                "before target",
                guild=self.guild,
                channel=None,
                author=self.alice,
                created_at=datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc),
            ),
            make_msg(
                200000000000000002,
                "the target",
                guild=self.guild,
                channel=None,
                author=self.alice,
                created_at=datetime(2026, 5, 1, 12, 1, tzinfo=timezone.utc),
            ),
        ]
        self.other = make_channel(
            20,
            "off-topic",
            guild=self.guild,
            allowed_user_ids={100, 999},
            messages=self.other_msgs,
        )
        self.private = make_channel(
            99,
            "mod-chat",
            guild=self.guild,
            allowed_user_ids={999},
            messages=self.other_msgs,
        )
        self.guild.text_channels = [self.general, self.other, self.private]
        self.guild.get_member = lambda uid: {100: self.alice, 999: self.bot}.get(uid)
        self.guild.get_channel_or_thread = lambda cid: {
            10: self.general,
            20: self.other,
            99: self.private,
        }.get(cid)
        self.trigger = make_msg(1, "check off-topic", guild=self.guild, channel=self.general, author=self.alice)

    async def test_reads_other_accessible_channel_around_message_id_in_order(self):
        with patch("builtins.print"):
            raw = await execute_tool_call(
                self.trigger,
                SimpleNamespace(
                    name="read_channel_history",
                    arguments={
                        "channel": "#off-topic",
                        "around": "200000000000000002",
                        "limit": 150,
                    },
                ),
            )

        payload = json.loads(raw)
        self.assertEqual(20, payload["channel_id"])
        self.assertEqual("off-topic", payload["channel"])
        self.assertEqual("200000000000000002", payload["around"])
        self.assertEqual(
            ["before target", "the target", "after target"],
            [m["content"] for m in payload["messages"]],
        )
        # Clamped to Discord's 100-message cap for around=
        self.assertEqual(100, self.other.history_calls[0]["limit"])
        self.assertEqual(200000000000000002, self.other.history_calls[0]["around"].id)

    async def test_blocks_unreadable_other_channel(self):
        with patch("builtins.print"):
            raw = await execute_tool_call(
                self.trigger,
                SimpleNamespace(
                    name="read_channel_history",
                    arguments={"channel": "mod-chat"},
                ),
            )

        payload = json.loads(raw)
        self.assertIn("error", payload)
        self.assertEqual([], self.private.history_calls)

    async def test_rejects_around_combined_with_before_or_after(self):
        with self.assertRaises(ValueError), patch("builtins.print"):
            await execute_tool_call(
                self.trigger,
                SimpleNamespace(
                    name="read_channel_history",
                    arguments={
                        "around": "200000000000000002",
                        "before": "200000000000000003",
                    },
                ),
            )


class GetDiscordContextToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        spotify = SimpleNamespace(title="Plastic Love", artist="Mariya Takeuchi")
        game = SimpleNamespace(type=SimpleNamespace(name="playing"), name="Elden Ring", details="Limgrave")
        custom = SimpleNamespace(type=SimpleNamespace(name="custom"), emoji="🍲", state="making hotpot", name="Custom Status")

        self.alice = make_member(
            100,
            "alice",
            display_name="Ali",
            status="online",
            activities=[spotify, custom],
            voice=SimpleNamespace(self_stream=True, self_video=False, self_deaf=False, deaf=False, self_mute=False, mute=False),
        )
        self.bob = make_member(
            200,
            "bob",
            status="dnd",
            activities=[game],
            voice=SimpleNamespace(self_stream=False, self_video=False, self_deaf=False, deaf=False, self_mute=True, mute=False),
        )
        self.charlie = make_member(300, "charlie", status="offline")
        self.bot = make_member(999, "nabemono", bot=True, status="online")

        self.guild = SimpleNamespace(
            id=1,
            name="Hotpot HQ",
            member_count=4,
            me=self.bot,
            members=[self.alice, self.bob, self.charlie, self.bot],
            text_channels=[],
            threads=[],
            voice_channels=[],
            stage_channels=[],
            forums=[],
            roles=[
                SimpleNamespace(id=1, name="@everyone", color=SimpleNamespace(value=0), mentionable=False, members=[], is_default=lambda: True),
                SimpleNamespace(id=2, name="Foodies", color=SimpleNamespace(value=0xFF88AA), mentionable=True, members=[self.alice, self.bob], is_default=lambda: False),
            ],
            emojis=[
                SimpleNamespace(id=701, name="cat_stare", animated=False, available=True),
                SimpleNamespace(id=702, name="blob_bounce", animated=True, available=True),
            ],
            stickers=[
                SimpleNamespace(id=801, name="betanine", description="wave", emoji="👋", available=True),
            ],
        )
        self.general = make_channel(
            10, "general", guild=self.guild, topic="Main chat", category_name="Text", allowed_user_ids={100, 999}
        )
        self.secret = make_channel(
            99, "staff", guild=self.guild, topic="Top secret", category_name="Admin", allowed_user_ids={999}
        )
        self.thread = make_channel(
            11, "ramen-debate", guild=self.guild, ch_type="public_thread", parent=self.general, allowed_user_ids={100, 999}
        )
        self.vc = make_channel(
            30, "Lounge", guild=self.guild, ch_type="voice", category_name="Voice", allowed_user_ids={100, 999}, members=[self.alice, self.bob]
        )
        self.secret_vc = make_channel(
            31, "Mod VC", guild=self.guild, ch_type="voice", allowed_user_ids={999}, members=[self.bot]
        )
        self.guild.text_channels = [self.general, self.secret]
        self.guild.threads = [self.thread]
        self.guild.voice_channels = [self.vc, self.secret_vc]
        self.guild.get_member = lambda uid: {100: self.alice, 200: self.bob, 300: self.charlie, 999: self.bot}.get(uid)
        self.trigger = make_msg(1, "whats going on", guild=self.guild, channel=self.general, author=self.alice)

    async def test_default_sections_show_accessible_channels_threads_and_voice_only(self):
        with patch("builtins.print"):
            payload = json.loads(
                await execute_tool_call(
                    self.trigger,
                    SimpleNamespace(name="get_discord_context", arguments={}),
                )
            )

        self.assertEqual("Hotpot HQ", payload["server"]["name"])
        self.assertEqual(["general"], [c["name"] for c in payload["channels"]])
        self.assertEqual(["ramen-debate"], [t["name"] for t in payload["threads"]])
        self.assertEqual(["Lounge"], [v["name"] for v in payload["voice"]])
        vc_members = payload["voice"][0]["members"]
        self.assertEqual(["alice", "bob"], [m["name"] for m in vc_members])
        self.assertEqual(["streaming"], vc_members[0]["state"])
        self.assertEqual(["muted"], vc_members[1]["state"])
        # Non-default sections omitted unless requested
        self.assertNotIn("emojis", payload)
        self.assertNotIn("roles", payload)

    async def test_requested_sections_online_roles_emojis_stickers(self):
        with patch("builtins.print"):
            payload = json.loads(
                await execute_tool_call(
                    self.trigger,
                    SimpleNamespace(
                        name="get_discord_context",
                        arguments={"sections": ["online", "roles", "emojis", "stickers"]},
                    ),
                )
            )

        online_names = [m["name"] for m in payload["online"]["members"]]
        self.assertEqual(["alice", "bob", "nabemono"], online_names)
        self.assertIn("Listening to Plastic Love by Mariya Takeuchi", payload["online"]["members"][0]["activities"])
        self.assertIn("Playing Elden Ring (Limgrave)", payload["online"]["members"][1]["activities"])

        self.assertEqual(["Foodies"], [r["name"] for r in payload["roles"]["roles"]])
        self.assertEqual("#ff88aa", payload["roles"]["roles"][0]["color"])

        self.assertEqual(
            ["<:cat_stare:701>", "<a:blob_bounce:702>"],
            [e["syntax"] for e in payload["emojis"]["emojis"]],
        )
        self.assertEqual(["betanine"], [s["name"] for s in payload["stickers"]["stickers"]])

    async def test_dm_returns_clean_note_and_invalid_section_raises(self):
        dm_msg = make_msg(1, "hi", guild=None, channel=SimpleNamespace(id=555), author=self.alice)
        with patch("builtins.print"):
            dm_res = json.loads(
                await execute_tool_call(
                    dm_msg,
                    SimpleNamespace(name="get_discord_context", arguments={}),
                )
            )
        self.assertTrue(dm_res["dm"])

        with self.assertRaises(ValueError), patch("builtins.print"):
            await execute_tool_call(
                self.trigger,
                SimpleNamespace(
                    name="get_discord_context",
                    arguments={"sections": ["not_a_section"]},
                ),
            )


if __name__ == "__main__":
    unittest.main()
