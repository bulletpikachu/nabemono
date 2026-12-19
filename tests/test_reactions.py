import asyncio
from datetime import datetime, timedelta, timezone
import math
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import discord

from src import reactions
from src.reactions import (
    EMOJIS_BY_KEY,
    REACTION_EMOJIS,
    ReactionManager,
    build_input,
    build_questions,
    format_existing_reactions,
    parse_decision,
)


def make_reaction(emoji, count=1, me=False):
    return SimpleNamespace(emoji=emoji, count=count, me=me)


def make_message(
    message_id=100,
    author_id=200,
    author_name="alice",
    content="that pun was awful",
    reactions_list=None,
    created_at=None,
    attachments=None,
    embeds=None,
):
    msg = SimpleNamespace(
        id=message_id,
        author=SimpleNamespace(id=author_id, name=author_name, bot=False),
        content=content,
        mentions=[],
        reactions=list(reactions_list or []),
        created_at=created_at or datetime(2026, 12, 16, 8, 0, tzinfo=timezone.utc),
        attachments=list(attachments or []),
        embeds=list(embeds or []),
        stickers=[],
        add_reaction=AsyncMock(),
    )
    return msg


def make_payload(
    message_id=100,
    channel_id=999,
    user_id=300,
    member_bot=False,
    message_author_id=200,
):
    return SimpleNamespace(
        message_id=message_id,
        channel_id=channel_id,
        user_id=user_id,
        member=SimpleNamespace(bot=member_bot),
        message_author_id=message_author_id,
    )


def make_client(bot_id=1, cached_messages=None, fetched_message=None):
    cached = dict(cached_messages or {})
    channel = SimpleNamespace(fetch_message=AsyncMock(return_value=fetched_message))
    return SimpleNamespace(
        user=SimpleNamespace(id=bot_id, name="nabemono"),
        _connection=SimpleNamespace(_get_message=lambda mid: cached.get(mid)),
        get_channel=lambda cid: channel,
        channel=channel,
    )


def decision_result(noul=0.85, choice="tomato", probs=None):
    return SimpleNamespace(
        answers={
            "react": SimpleNamespace(noul=noul),
            "emoji": SimpleNamespace(
                choice=choice,
                probabilities=probs if probs is not None else {choice: 0.9},
            ),
        }
    )


class ReactionHelpersTests(unittest.TestCase):
    def test_six_emojis_registered_with_expected_discord_formats(self):
        self.assertEqual(6, len(REACTION_EMOJIS))
        self.assertEqual(
            "nabemono_thumbs:1582672589745168414",
            EMOJIS_BY_KEY["nabemono_thumbs"].discord_emoji,
        )
        self.assertEqual(
            "nabemono_cool:1582672582434365440",
            EMOJIS_BY_KEY["nabemono_cool"].discord_emoji,
        )
        self.assertEqual(
            "nabemono_surprised:1582672580504981614",
            EMOJIS_BY_KEY["nabemono_surprised"].discord_emoji,
        )
        self.assertEqual(
            "nabemono_angry:1582672578919665714",
            EMOJIS_BY_KEY["nabemono_angry"].discord_emoji,
        )
        self.assertEqual(
            "nabemono_blush:1582672576818454538",
            EMOJIS_BY_KEY["nabemono_blush"].discord_emoji,
        )
        self.assertEqual("\U0001f345", EMOJIS_BY_KEY["tomato"].discord_emoji)

    def test_format_existing_reactions_sorts_and_formats_custom_and_unicode(self):
        custom = SimpleNamespace(id=12345, name="kekw")
        formatted = format_existing_reactions(
            [
                make_reaction("\U0001f480", count=2),
                make_reaction(custom, count=4),
                make_reaction("\U0001f602", count=1),
            ]
        )
        self.assertEqual(":kekw: x4, \U0001f480 x2, \U0001f602 x1", formatted)
        self.assertEqual("(none)", format_existing_reactions([]))

    def test_build_input_includes_existing_reactions_context_and_embeds(self):
        prior = make_message(message_id=98, author_name="bob", content="tell me a joke")
        target = make_message(
            message_id=100,
            author_name="alice",
            content="why did the chicken cross the road",
            reactions_list=[
                make_reaction("\U0001f62d", count=3),
                make_reaction(SimpleNamespace(id=55, name="booo"), count=2),
            ],
            embeds=[SimpleNamespace(title="Event", description="React to RSVP")],
        )
        text = build_input(target, recent_messages=[prior, target])
        self.assertIn("Recent channel context:", text)
        self.assertIn("bob: tell me a joke", text)
        self.assertIn("Target Discord message:", text)
        self.assertIn("alice: why did the chicken cross the road [embed: Event — React to RSVP]", text)
        self.assertIn("Existing reactions: \U0001f62d x3, :booo: x2", text)

    def test_build_questions_mentions_opt_in_and_lists_all_emojis(self):
        questions = build_questions()
        self.assertEqual("noul", questions["react"]["type"])
        self.assertIn("opt-in", questions["react"]["instructions"].lower())
        self.assertIn("attending", questions["react"]["instructions"].lower())
        self.assertIn("\U0001f345", questions["react"]["instructions"])
        self.assertEqual("choice", questions["emoji"]["type"])
        self.assertEqual(set(EMOJIS_BY_KEY.keys()), set(questions["emoji"]["criteria"].keys()))

    def test_parse_decision_handles_sdk_dict_and_invalid_inputs(self):
        parsed = parse_decision(decision_result(0.82, "nabemono_cool", {"nabemono_cool": 0.77}))
        self.assertEqual(
            {
                "react": True,
                "confidence": 0.82,
                "emoji_key": "nabemono_cool",
                "emoji_probability": 0.77,
            },
            parsed,
        )

        raw = {
            "answers": {
                "react": {"noul": 1.5},
                "emoji": {"choice": "unknown_emoji", "probabilities": {"unknown_emoji": 0.9}},
            }
        }
        parsed_raw = parse_decision(raw)
        self.assertEqual(1.0, parsed_raw["confidence"])
        self.assertEqual("", parsed_raw["emoji_key"])

        for bad in [None, {}, {"answers": {"react": {"noul": math.nan}}}, {"answers": {"react": {"noul": True}}}]:
            self.assertIsNone(parse_decision(bad))


class ReactionManagerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 16, 8, 5, tzinfo=timezone.utc)

    async def test_triggers_at_threshold_across_multiple_emojis_in_any_channel(self):
        msg = make_message(
            message_id=100,
            reactions_list=[
                make_reaction("\U0001f602", count=3),
                make_reaction("\U0001f480", count=2),
            ],
            created_at=self.now - timedelta(minutes=2),
        )
        client = make_client(cached_messages={100: msg})
        manager = ReactionManager(min_reactions=5, min_confidence=0.55, now_utc=lambda: self.now)

        with patch.object(
            reactions.gemini,
            "decide",
            new=AsyncMock(return_value=decision_result(0.88, "tomato")),
        ) as mock_decide:
            reacted = await manager.handle_raw_reaction_add(
                client, make_payload(message_id=100, channel_id=777777)
            )

        self.assertTrue(reacted)
        mock_decide.assert_awaited_once()
        # Verify existing reactions were passed in the decision input.
        decide_input = mock_decide.await_args.args[1]
        self.assertIn("\U0001f602 x3, \U0001f480 x2", decide_input)
        msg.add_reaction.assert_awaited_once_with("\U0001f345")

        # Subsequent reactions on the same message must not re-run the decision model.
        with patch.object(reactions.gemini, "decide", new=AsyncMock()) as mock_decide_again:
            reacted_again = await manager.handle_raw_reaction_add(
                client, make_payload(message_id=100, channel_id=777777, user_id=301)
            )
        self.assertFalse(reacted_again)
        mock_decide_again.assert_not_called()

    async def test_custom_application_emoji_passed_as_name_colon_id(self):
        msg = make_message(
            message_id=101,
            reactions_list=[make_reaction("\U0001f525", count=5)],
            created_at=self.now - timedelta(minutes=1),
        )
        client = make_client(fetched_message=msg)
        manager = ReactionManager(min_reactions=5, min_confidence=0.55, now_utc=lambda: self.now)

        with patch.object(
            reactions.gemini,
            "decide",
            new=AsyncMock(return_value=decision_result(0.91, "nabemono_cool")),
        ):
            reacted = await manager.handle_raw_reaction_add(client, make_payload(message_id=101))

        self.assertTrue(reacted)
        client.channel.fetch_message.assert_awaited_once_with(101)
        msg.add_reaction.assert_awaited_once_with("nabemono_cool:1582672582434365440")

    async def test_below_threshold_waits_until_fifth_reaction(self):
        msg = make_message(
            message_id=102,
            reactions_list=[make_reaction("\U0001f44d", count=4)],
            created_at=self.now - timedelta(minutes=1),
        )
        client = make_client(cached_messages={102: msg})
        manager = ReactionManager(min_reactions=5, min_confidence=0.55, now_utc=lambda: self.now)

        with patch.object(
            reactions.gemini,
            "decide",
            new=AsyncMock(return_value=decision_result(0.9, "nabemono_thumbs")),
        ) as mock_decide:
            first = await manager.handle_raw_reaction_add(client, make_payload(message_id=102))
            self.assertFalse(first)
            mock_decide.assert_not_called()

            msg.reactions[0].count = 5
            second = await manager.handle_raw_reaction_add(client, make_payload(message_id=102))
            self.assertTrue(second)
            mock_decide.assert_awaited_once()
            msg.add_reaction.assert_awaited_once_with("nabemono_thumbs:1582672589745168414")

    async def test_never_reacts_to_own_messages(self):
        # Fast path via payload.message_author_id
        client = make_client(bot_id=1)
        manager = ReactionManager(min_reactions=5, now_utc=lambda: self.now)
        with patch.object(reactions.gemini, "decide", new=AsyncMock()) as mock_decide:
            reacted = await manager.handle_raw_reaction_add(
                client, make_payload(message_id=103, message_author_id=1)
            )
        self.assertFalse(reacted)
        client.channel.fetch_message.assert_not_called()
        mock_decide.assert_not_called()

        # Fallback path when payload.message_author_id is None
        own_msg = make_message(
            message_id=104,
            author_id=1,
            reactions_list=[make_reaction("\U0001f44d", count=6)],
            created_at=self.now,
        )
        client2 = make_client(bot_id=1, cached_messages={104: own_msg})
        with patch.object(reactions.gemini, "decide", new=AsyncMock()) as mock_decide2:
            reacted2 = await manager.handle_raw_reaction_add(
                client2, make_payload(message_id=104, message_author_id=None)
            )
        self.assertFalse(reacted2)
        mock_decide2.assert_not_called()
        own_msg.add_reaction.assert_not_called()

    async def test_ignores_bot_reactions_and_already_reacted_messages(self):
        msg = make_message(
            message_id=105,
            reactions_list=[make_reaction("\U0001f44d", count=5, me=True)],
            created_at=self.now,
        )
        client = make_client(bot_id=1, cached_messages={105: msg})
        manager = ReactionManager(min_reactions=5, now_utc=lambda: self.now)

        with patch.object(reactions.gemini, "decide", new=AsyncMock()) as mock_decide:
            # Bot's own reaction event
            self.assertFalse(
                await manager.handle_raw_reaction_add(
                    client, make_payload(message_id=105, user_id=1)
                )
            )
            # Another bot's reaction event
            self.assertFalse(
                await manager.handle_raw_reaction_add(
                    client, make_payload(message_id=105, user_id=2, member_bot=True)
                )
            )
            # Human reaction on message nabemono already reacted to (e.g. before restart)
            self.assertFalse(
                await manager.handle_raw_reaction_add(
                    client, make_payload(message_id=105, user_id=3, member_bot=False)
                )
            )
        mock_decide.assert_not_called()

    async def test_skips_below_confidence_and_marks_handled(self):
        msg = make_message(
            message_id=106,
            content="React if you are attending Saturday's event!",
            reactions_list=[make_reaction("\u2705", count=5)],
            created_at=self.now,
        )
        client = make_client(cached_messages={106: msg})
        manager = ReactionManager(min_reactions=5, min_confidence=0.55, now_utc=lambda: self.now)

        with patch.object(
            reactions.gemini,
            "decide",
            new=AsyncMock(return_value=decision_result(0.12, "nabemono_thumbs")),
        ) as mock_decide:
            first = await manager.handle_raw_reaction_add(client, make_payload(message_id=106))
            second = await manager.handle_raw_reaction_add(client, make_payload(message_id=106, user_id=301))

        self.assertFalse(first)
        self.assertFalse(second)
        mock_decide.assert_awaited_once()
        msg.add_reaction.assert_not_called()

    async def test_skips_stale_messages(self):
        old_msg = make_message(
            message_id=107,
            reactions_list=[make_reaction("\U0001f44d", count=5)],
            created_at=self.now - timedelta(hours=48),
        )
        client = make_client(cached_messages={107: old_msg})
        manager = ReactionManager(
            min_reactions=5,
            max_message_age_seconds=86400,
            now_utc=lambda: self.now,
        )
        with patch.object(reactions.gemini, "decide", new=AsyncMock()) as mock_decide:
            reacted = await manager.handle_raw_reaction_add(client, make_payload(message_id=107))
        self.assertFalse(reacted)
        mock_decide.assert_not_called()

    async def test_concurrent_events_deduplicated_in_flight(self):
        msg = make_message(
            message_id=108,
            reactions_list=[make_reaction("\U0001f602", count=5)],
            created_at=self.now,
        )
        client = make_client(cached_messages={108: msg})
        manager = ReactionManager(min_reactions=5, now_utc=lambda: self.now)

        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_decide(*_args, **_kwargs):
            started.set()
            await release.wait()
            return decision_result(0.9, "nabemono_blush")

        with patch.object(reactions.gemini, "decide", side_effect=slow_decide) as mock_decide:
            task1 = asyncio.create_task(
                manager.handle_raw_reaction_add(client, make_payload(message_id=108, user_id=300))
            )
            await started.wait()
            task2 = asyncio.create_task(
                manager.handle_raw_reaction_add(client, make_payload(message_id=108, user_id=301))
            )
            release.set()
            res1, res2 = await asyncio.gather(task1, task2)

        self.assertEqual([True, False], [res1, res2])
        self.assertEqual(1, mock_decide.call_count)
        msg.add_reaction.assert_awaited_once_with("nabemono_blush:1582672576818454538")

    async def test_handles_discord_http_error_on_add_reaction(self):
        msg = make_message(
            message_id=109,
            reactions_list=[make_reaction("\U0001f602", count=5)],
            created_at=self.now,
        )
        response = SimpleNamespace(status=400, reason="Bad Request")
        msg.add_reaction = AsyncMock(
            side_effect=discord.HTTPException(response, "Unknown Emoji")
        )
        client = make_client(cached_messages={109: msg})
        manager = ReactionManager(min_reactions=5, now_utc=lambda: self.now)

        with patch.object(
            reactions.gemini,
            "decide",
            new=AsyncMock(return_value=decision_result(0.9, "nabemono_angry")),
        ):
            reacted = await manager.handle_raw_reaction_add(client, make_payload(message_id=109))

        self.assertFalse(reacted)

    async def test_denied_decision_logs_only_in_verbose_mode(self):
        self.addCleanup(reactions.autonomy.set_verbose, reactions.autonomy.verbose())

        for enabled, expected in ((False, 0), (True, 1)):
            reactions.autonomy.set_verbose(enabled)
            msg = make_message(
                message_id=200 + int(enabled),
                content="React if you're attending!",
                reactions_list=[make_reaction("\u2705", count=5)],
                created_at=self.now,
            )
            client = make_client(cached_messages={msg.id: msg})
            manager = ReactionManager(min_reactions=5, min_confidence=0.55, now_utc=lambda: self.now)

            with patch.object(
                reactions.gemini,
                "decide",
                new=AsyncMock(return_value=decision_result(0.18, "nabemono_thumbs")),
            ), patch("builtins.print") as printer:
                reacted = await manager.handle_raw_reaction_add(
                    client, make_payload(message_id=msg.id)
                )

            self.assertFalse(reacted)
            lines = [call.args[0] for call in printer.call_args_list]
            denied_lines = [line for line in lines if "denied #" in line and "p(yes)=0.18" in line]
            self.assertEqual(expected, len(denied_lines), lines)


if __name__ == "__main__":
    unittest.main()
