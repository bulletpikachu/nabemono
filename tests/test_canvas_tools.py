import json
import unittest
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

from src.tools import execute_tool_call


class CanvasToolsTests(unittest.IsolatedAsyncioTestCase):
    async def test_canvas_search_filters_by_course_query_and_uid_with_descriptions(self):
        # Use lightweight stand-ins so this test runs even without icalendar installed.
        now = datetime(2026, 12, 5, 18, 0, tzinfo=timezone.utc)
        conn = SimpleNamespace(
            user_id=1,
            feed_url="https://canvas.example.edu/feed.ics",
            timezone="America/Los_Angeles",
            lookahead_days=7,
            next_summary_at=now,
            last_refresh_at=now,
        )
        events = (
            SimpleNamespace(
                uid="assign-cs-1",
                title="Binary Tree Lab",
                due_at=datetime(2026, 12, 6, 7, 59, tzinfo=timezone.utc),
                due_date=None,
                all_day=False,
                url="https://canvas.example.edu/courses/1/assignments/1",
                course="CS 104",
                kind="assignment",
                description="Implement AVL rotations and submit via Gradescope.",
            ),
            SimpleNamespace(
                uid="assign-eng-2",
                title="Final Essay",
                due_at=None,
                due_date=date(2026, 12, 10),
                all_day=True,
                url="https://canvas.example.edu/courses/2/assignments/2",
                course="WRIT 150",
                kind="assignment",
                description="2000 words double spaced.",
            ),
            SimpleNamespace(
                uid="event-cs-3",
                title="Office Hours",
                due_at=datetime(2026, 12, 7, 20, 0, tzinfo=timezone.utc),
                due_date=None,
                all_day=False,
                url=None,
                course="CS 104",
                kind="event",
                description=None,
            ),
        )

        # Build a lightweight fake canvas_service matching CanvasService.upcoming/search.
        zone = ZoneInfo(conn.timezone)

        class FakeUpcoming:
            def __init__(self, items, days=7):
                self.connection = conn
                self.events = tuple(items)
                self.days = days
                self.stale = False
                self.refresh_error = None

        async def fake_upcoming(user_id, *, days=None):
            return FakeUpcoming(events, days=days or 7)

        async def fake_search(user_id, *, query=None, course=None, uid=None, kind=None, days=None, include_past=False):
            matched = []
            for ev in events:
                if uid and ev.uid != uid:
                    continue
                if course and (not ev.course or course.lower() not in ev.course.lower()):
                    continue
                if kind and ev.kind != kind:
                    continue
                if query:
                    blob = " ".join(p for p in (ev.title, ev.course, ev.description) if p).lower()
                    if query.lower() not in blob:
                        continue
                matched.append(ev)
            return FakeUpcoming(matched, days=days or 0)

        def fake_upcoming_payload(res):
            return {
                "days": res.days,
                "timezone": res.connection.timezone,
                "items": [
                    {
                        "uid": e.uid,
                        "title": e.title,
                        "course": e.course,
                        "kind": e.kind,
                        "due_at": e.due_at.astimezone(zone).isoformat() if e.due_at else e.due_date.isoformat(),
                        "all_day": e.all_day,
                        "url": e.url,
                        "has_description": bool(e.description),
                    }
                    for e in res.events
                ],
            }

        def fake_search_payload(res, *, include_description=True):
            items = []
            for e in res.events:
                item = {
                    "uid": e.uid,
                    "title": e.title,
                    "course": e.course,
                    "kind": e.kind,
                    "has_description": bool(e.description),
                }
                if include_description and e.description:
                    item["description"] = e.description
                items.append(item)
            return {"count": len(items), "total_matches": len(items), "items": items}

        fake_service_module = SimpleNamespace(
            canvas_service=SimpleNamespace(upcoming=fake_upcoming, search=fake_search),
            upcoming_payload=fake_upcoming_payload,
            search_payload=fake_search_payload,
        )

        msg = SimpleNamespace(author=SimpleNamespace(id=1))
        with patch.dict("sys.modules", {"src.canvas.service": fake_service_module}), patch("builtins.print"):
            up = json.loads(
                await execute_tool_call(
                    msg, SimpleNamespace(name="canvas_upcoming", arguments={"days": 7})
                )
            )
            by_course = json.loads(
                await execute_tool_call(
                    msg,
                    SimpleNamespace(
                        name="canvas_search",
                        arguments={"course": "CS 104", "kind": "assignment"},
                    ),
                )
            )
            by_query = json.loads(
                await execute_tool_call(
                    msg,
                    SimpleNamespace(
                        name="canvas_search",
                        arguments={"query": "Gradescope"},
                    ),
                )
            )
            by_uid = json.loads(
                await execute_tool_call(
                    msg,
                    SimpleNamespace(
                        name="canvas_search",
                        arguments={"uid": "assign-eng-2"},
                    ),
                )
            )

        self.assertEqual(3, len(up["items"]))
        self.assertEqual("assign-cs-1", up["items"][0]["uid"])
        self.assertTrue(up["items"][0]["has_description"])
        self.assertFalse(up["items"][2]["has_description"])

        self.assertEqual(1, by_course["count"])
        self.assertEqual("Binary Tree Lab", by_course["items"][0]["title"])
        self.assertIn("AVL rotations", by_course["items"][0]["description"])

        self.assertEqual(1, by_query["count"])
        self.assertEqual("assign-cs-1", by_query["items"][0]["uid"])

        self.assertEqual(1, by_uid["count"])
        self.assertEqual("2000 words double spaced.", by_uid["items"][0]["description"])


if __name__ == "__main__":
    unittest.main()
