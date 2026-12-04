import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from src.message_index import (
    MessageIndexStore,
    build_fts5_query,
    record_from_discord_message,
)


def make_discord_message(
    message_id: int,
    content: str = "",
    *,
    guild_id: int | None = 1,
    channel_id: int = 10,
    channel_name: str = "general",
    parent_channel_id: int | None = None,
    author_id: int = 100,
    author_name: str = "alice",
    author_display_name: str = "Alice",
    author_global_name: str = "Alice G",
    author_bot: bool = False,
    created_at: datetime | None = None,
    edited_at: datetime | None = None,
    pinned: bool = False,
    reply_to_id: int | None = None,
    attachments=None,
    embeds=None,
    mentions=None,
):
    channel = SimpleNamespace(
        id=channel_id,
        name=channel_name,
        parent_id=parent_channel_id,
    )
    guild = SimpleNamespace(id=guild_id) if guild_id is not None else None
    author = SimpleNamespace(
        id=author_id,
        name=author_name,
        display_name=author_display_name,
        global_name=author_global_name,
        bot=author_bot,
    )
    reference = SimpleNamespace(message_id=reply_to_id) if reply_to_id is not None else None
    return SimpleNamespace(
        id=message_id,
        content=content,
        guild=guild,
        channel=channel,
        author=author,
        created_at=created_at or datetime(2026, 5, 1, 12, 0, message_id % 60, tzinfo=timezone.utc),
        edited_at=edited_at,
        pinned=pinned,
        reference=reference,
        attachments=attachments or [],
        embeds=embeds or [],
        mentions=mentions or [],
    )


class Fts5QueryBuilderTests(unittest.TestCase):
    def test_handles_plain_phrases_wildcards_punctuation_and_operators(self):
        self.assertIsNone(build_fts5_query(""))
        self.assertIsNone(build_fts5_query("   ??? --- "))
        self.assertEqual('"ramen" "noodles"', build_fts5_query("ramen noodles"))
        self.assertEqual('"hot pot" "tonight"', build_fts5_query('"hot pot" tonight'))
        self.assertEqual('"ramen"*', build_fts5_query("ramen*"))
        self.assertEqual('"OR" "NOT" "c++"', build_fts5_query("OR NOT c++"))
        self.assertEqual('"don\'t" "foo:bar"', build_fts5_query("don't foo:bar"))
        self.assertEqual('"unmatched"', build_fts5_query('"unmatched'))


class MessageIndexStoreTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "index.sqlite3"
        self.store = MessageIndexStore(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_fts5_search_matches_content_embeds_attachments_and_diacritics(self):
        self.store.upsert_messages(
            [
                make_discord_message(
                    1001,
                    "Let's grab café ramen tonight!",
                    channel_id=10,
                    channel_name="food",
                    created_at=datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc),
                ),
                make_discord_message(
                    1002,
                    "Here is the paper",
                    channel_id=10,
                    channel_name="food",
                    attachments=[
                        SimpleNamespace(
                            id=1,
                            filename="quantum_notes.pdf",
                            content_type="application/pdf",
                            url="https://cdn.example/quantum_notes.pdf",
                        )
                    ],
                    created_at=datetime(2026, 5, 1, 11, 0, tzinfo=timezone.utc),
                ),
                make_discord_message(
                    1003,
                    "Check this out",
                    channel_id=20,
                    channel_name="links",
                    embeds=[
                        SimpleNamespace(
                            title="Ichiran Ramen Guide",
                            description="Best broth in Tokyo",
                            url="https://example.com/ramen",
                            type="link",
                            author=None,
                            footer=None,
                            fields=[],
                            image=None,
                            thumbnail=None,
                            video=None,
                        )
                    ],
                    created_at=datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc),
                ),
            ]
        )

        # Diacritics stripped (cafe matches café)
        cafe_hits = self.store.search(query="cafe")
        self.assertEqual([1001], [m.message_id for m in cafe_hits.messages])

        # Matches both body (1001) and embed title (1003); recent puts 1003 first,
        # relevant weights content (10.0) above embed_text (3.0) so 1001 comes first.
        recent_ramen = self.store.search(query="ramen", sort="recent")
        self.assertEqual([1003, 1001], [m.message_id for m in recent_ramen.messages])

        relevant_ramen = self.store.search(query="ramen", sort="relevant")
        self.assertEqual([1001, 1003], [m.message_id for m in relevant_ramen.messages])

        # Attachment filename search
        pdf_hits = self.store.search(query="quantum_notes")
        self.assertEqual([1002], [m.message_id for m in pdf_hits.messages])

        # Phrase search
        phrase_hits = self.store.search(query='"broth in Tokyo"')
        self.assertEqual([1003], [m.message_id for m in phrase_hits.messages])

        # Punctuation-heavy query never crashes
        punct_hits = self.store.search(query="don't (ramen) OR NOT c++ ???")
        self.assertEqual([], punct_hits.messages)

        self.store.check_fts_integrity()

    def test_edit_preserves_original_and_shows_original_then_latest_edited(self):
        v1 = make_discord_message(
            2001,
            "i hate pineapple pizza",
            created_at=datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc),
        )
        self.store.upsert_message(v1)

        # First edit
        v2 = make_discord_message(
            2001,
            "i tolerate pineapple pizza",
            created_at=datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc),
            edited_at=datetime(2026, 5, 1, 10, 5, tzinfo=timezone.utc),
        )
        self.store.record_edit(v1, v2)

        # Second edit: original_content must still remain v1!
        v3 = make_discord_message(
            2001,
            "i love pineapple pizza",
            created_at=datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc),
            edited_at=datetime(2026, 5, 1, 10, 10, tzinfo=timezone.utc),
        )
        self.store.record_edit(v2, v3)

        stored = self.store.get_message(2001)
        self.assertIsNotNone(stored)
        self.assertEqual("i hate pineapple pizza", stored.original_content)
        self.assertEqual("i love pineapple pizza", stored.content)
        self.assertTrue(stored.has_edit_history)

        # Backfill re-seeing v3 must NOT overwrite original_content
        self.store.upsert_message(v3)
        stored_after_backfill = self.store.get_message(2001)
        self.assertEqual("i hate pineapple pizza", stored_after_backfill.original_content)
        self.assertEqual("i love pineapple pizza", stored_after_backfill.content)

        # Payload shows original_content BEFORE content
        payload = stored_after_backfill.to_payload()
        keys = list(payload.keys())
        self.assertTrue(payload["edited"])
        self.assertEqual("i hate pineapple pizza", payload["original_content"])
        self.assertEqual("i love pineapple pizza", payload["content"])
        self.assertLess(keys.index("original_content"), keys.index("content"))

        # Formatted text shows original first, then latest edited
        self.assertEqual(
            "[original] i hate pineapple pizza\n[edited] i love pineapple pizza",
            stored_after_backfill.format_content(),
        )

        # FTS5 finds the message by EITHER original or edited terms (and not dropped intermediate v2)
        self.assertEqual([2001], [m.message_id for m in self.store.search(query="hate").messages])
        self.assertEqual([2001], [m.message_id for m in self.store.search(query="love").messages])
        self.assertEqual([], self.store.search(query="tolerate").messages)

        self.store.check_fts_integrity()

    def test_raw_edit_handles_partial_embed_unfurl_and_uncached_content_edits(self):
        self.store.upsert_message(
            make_discord_message(
                3001,
                "check https://example.com",
                created_at=datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc),
            )
        )

        # Embed-unfurl packet without "content" must NOT clear content or mark original_content
        changed = self.store.record_raw_edit(
            3001,
            {
                "id": "3001",
                "channel_id": "10",
                "embeds": [{"title": "Example Site", "url": "https://example.com"}],
            },
        )
        self.assertTrue(changed)
        after_unfurl = self.store.get_message(3001)
        self.assertEqual("check https://example.com", after_unfurl.content)
        self.assertIsNone(after_unfurl.original_content)
        self.assertTrue(after_unfurl.has_embed)

        # Uncached edit with new content snapshots original_content and updates content
        self.store.handle_raw_message_edit(
            SimpleNamespace(
                message_id=3001,
                channel_id=10,
                guild_id=1,
                cached_message=None,
                message=None,
                data={
                    "id": "3001",
                    "channel_id": "10",
                    "content": "actually check https://example.org",
                    "edited_timestamp": "2026-05-01T12:05:00+00:00",
                },
            )
        )
        after_edit = self.store.get_message(3001)
        self.assertEqual("check https://example.com", after_edit.original_content)
        self.assertEqual("actually check https://example.org", after_edit.content)
        self.assertEqual([3001], [m.message_id for m in self.store.search(query="Example Site").messages])
        self.assertEqual([3001], [m.message_id for m in self.store.search(query="actually").messages])
        self.store.check_fts_integrity()

    def test_delete_marks_deleted_while_preserving_content_and_edit_history(self):
        v1 = make_discord_message(
            4001,
            "secret typo",
            created_at=datetime(2026, 5, 1, 14, 0, tzinfo=timezone.utc),
        )
        v2 = make_discord_message(
            4001,
            "secret fixed",
            created_at=datetime(2026, 5, 1, 14, 0, tzinfo=timezone.utc),
            edited_at=datetime(2026, 5, 1, 14, 1, tzinfo=timezone.utc),
        )
        self.store.upsert_message(v1)
        self.store.record_edit(v1, v2)

        # Uncached delete keeps everything and marks deleted
        self.assertTrue(
            self.store.handle_raw_message_delete(
                SimpleNamespace(message_id=4001, channel_id=10, guild_id=1, cached_message=None),
                deleted_at=1777644120.0,
            )
        )

        stored = self.store.get_message(4001)
        self.assertTrue(stored.deleted)
        self.assertEqual(1777644120.0, stored.deleted_at)
        self.assertEqual("secret typo", stored.original_content)
        self.assertEqual("secret fixed", stored.content)

        payload = stored.to_payload()
        self.assertTrue(payload["deleted"])
        self.assertEqual("secret typo", payload["original_content"])
        self.assertEqual("secret fixed", payload["content"])
        self.assertIn("[deleted]", stored.format_content())

        # Still searchable by default, and filterable by deleted=True / deleted=False
        self.assertEqual([4001], [m.message_id for m in self.store.search(query="typo").messages])
        self.assertEqual([4001], [m.message_id for m in self.store.search(query="fixed", deleted=True).messages])
        self.assertEqual([], self.store.search(query="fixed", deleted=False).messages)

        # Bulk delete with one cached unindexed message and one already-indexed message
        msg_4002 = make_discord_message(4002, "bulk cached message")
        msg_4003 = make_discord_message(4003, "bulk already indexed")
        self.store.upsert_message(msg_4003)

        count = self.store.handle_raw_bulk_message_delete(
            SimpleNamespace(
                message_ids={4002, 4003},
                channel_id=10,
                guild_id=1,
                cached_messages=[msg_4002],
            )
        )
        self.assertEqual(2, count)
        self.assertTrue(self.store.get_message(4002).deleted)
        self.assertEqual("bulk cached message", self.store.get_message(4002).content)
        self.assertTrue(self.store.get_message(4003).deleted)
        self.assertEqual("bulk already indexed", self.store.get_message(4003).content)

        # Re-upserting never un-deletes a deleted message
        self.store.upsert_message(msg_4003)
        self.assertTrue(self.store.get_message(4003).deleted)

        self.store.check_fts_integrity()

    def test_discord_filters_permissions_threads_mentions_has_dates_and_pagination(self):
        self.store.upsert_messages(
            [
                make_discord_message(
                    100000000000000001,
                    "hey <@200> look at this pic https://img.example/cat",
                    guild_id=1,
                    channel_id=10,
                    channel_name="general",
                    author_id=100,
                    author_name="alice",
                    author_display_name="Ali",
                    created_at=datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc),
                    pinned=True,
                    attachments=[
                        SimpleNamespace(
                            id=1,
                            filename="cat.png",
                            content_type="image/png",
                            url="https://cdn.example/cat.png",
                        )
                    ],
                    mentions=[SimpleNamespace(id=200)],
                ),
                make_discord_message(
                    100000000000000002,
                    "thread reply about cats",
                    guild_id=1,
                    channel_id=11,
                    parent_channel_id=10,
                    channel_name="cat-thread",
                    author_id=200,
                    author_name="bob",
                    author_display_name="Bobby",
                    created_at=datetime(2026, 5, 1, 11, 0, tzinfo=timezone.utc),
                ),
                make_discord_message(
                    100000000000000003,
                    "secret mod talk about cats",
                    guild_id=1,
                    channel_id=99,
                    channel_name="mod-only",
                    author_id=300,
                    author_name="mod",
                    author_display_name="Mod",
                    created_at=datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc),
                ),
            ]
        )

        # Permission scoping excludes channel 99
        scoped = self.store.search(guild_id=1, allowed_channel_ids={10, 11})
        self.assertEqual(
            [100000000000000002, 100000000000000001],
            [m.message_id for m in scoped.messages],
        )
        # Empty allowlist returns empty
        self.assertEqual([], self.store.search(allowed_channel_ids=[]).messages)

        # Channel filter includes threads by default, can exclude them
        with_threads = self.store.search(channel_id=10, include_threads=True)
        self.assertEqual(2, with_threads.total_matches)
        without_threads = self.store.search(channel_id=10, include_threads=False)
        self.assertEqual([100000000000000001], [m.message_id for m in without_threads.messages])

        # Author filter by display name, username, or ID
        self.assertEqual(
            [100000000000000002],
            [m.message_id for m in self.store.search(author="bobby").messages],
        )
        self.assertEqual(
            [100000000000000001],
            [m.message_id for m in self.store.search(author="100").messages],
        )

        # Mentions + has + pinned filters
        filtered = self.store.search(
            mentions_user_id=200,
            has=["image", "file", "link"],
            pinned=True,
        )
        self.assertEqual([100000000000000001], [m.message_id for m in filtered.messages])

        with self.assertRaises(ValueError):
            self.store.search(has=["invalid_type"])

        # Snowflake and timestamp bounds
        after_id = self.store.search(after="100000000000000001", allowed_channel_ids={10, 11})
        self.assertEqual([100000000000000002], [m.message_id for m in after_id.messages])

        before_ts = self.store.search(before="2026-05-01T11:30:00Z")
        self.assertEqual(
            [100000000000000002, 100000000000000001],
            [m.message_id for m in before_ts.messages],
        )

        # Pagination
        page1 = self.store.search(guild_id=1, limit=2, offset=0)
        self.assertEqual(3, page1.total_matches)
        self.assertEqual(2, len(page1.messages))
        self.assertTrue(page1.has_more)

        page2 = self.store.search(guild_id=1, limit=2, offset=2)
        self.assertEqual(1, len(page2.messages))
        self.assertFalse(page2.has_more)

    async def test_backfill_and_incremental_catchup_respect_permissions(self):
        class FakeChannel:
            def __init__(self, cid, name, messages, *, readable=True):
                self.id = cid
                self.name = name
                self.guild = SimpleNamespace(id=1)
                self.parent_id = None
                self._messages = list(messages)
                self._readable = readable
                self.history_calls = []

            def permissions_for(self, member):
                return SimpleNamespace(
                    view_channel=self._readable,
                    read_message_history=self._readable,
                )

            async def history(self, **kwargs):
                self.history_calls.append(kwargs)
                after = kwargs.get("after")
                after_id = getattr(after, "id", 0) if after else 0
                for msg in self._messages:
                    if msg.id > after_id:
                        yield msg

        m1 = make_discord_message(5001, "first message", channel_id=10, channel_name="general")
        m2 = make_discord_message(5002, "second message", channel_id=10, channel_name="general")
        secret = make_discord_message(5003, "private", channel_id=99, channel_name="private")

        public_ch = FakeChannel(10, "general", [m2, m1], readable=True)
        private_ch = FakeChannel(99, "private", [secret], readable=False)
        guild = SimpleNamespace(
            id=1,
            me=SimpleNamespace(id=999),
            text_channels=[public_ch, private_ch],
            threads=[],
        )
        fake_client = SimpleNamespace(guilds=[guild])

        # First run: full backfill of public channel, skips private channel
        first_count = await self.store.backfill_client(fake_client, limit=50)
        self.assertEqual(2, first_count)
        self.assertEqual([], private_ch.history_calls)
        state = self.store.get_channel_sync_state(10)
        self.assertIsNotNone(state)
        self.assertTrue(state.backfill_complete)
        self.assertEqual(5001, state.oldest_message_id)
        self.assertEqual(5002, state.newest_message_id)

        # Second run: new message arrives; catch-up fetches only after=5002
        m3 = make_discord_message(5004, "third message", channel_id=10, channel_name="general")
        public_ch._messages.append(m3)

        second_count = await self.store.backfill_client(fake_client, limit=50)
        self.assertEqual(1, second_count)
        self.assertEqual(5002, public_ch.history_calls[-1]["after"].id)
        self.assertEqual(5004, self.store.get_channel_sync_state(10).newest_message_id)

        stats = self.store.stats(guild_id=1)
        self.assertEqual(3, stats["total_messages"])
        self.assertEqual(1, stats["channels"])
        self.store.check_fts_integrity()


if __name__ == "__main__":
    unittest.main()
