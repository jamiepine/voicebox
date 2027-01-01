"""Regression coverage for reordering a story with split clips (#1506).

Both halves of a split clip share one ``generation_id``. ``reorder_story_items``
used to key its lookup by generation, so the second half replaced the first
in the map, the set comparison still passed for ``[B, A, A]``, and the same
half was moved twice while the other kept its old start time and overlapped
another clip. The next start time also used the full generation length, so
trimmed clips got long gaps.
"""

from types import SimpleNamespace

import pytest

from backend.services import stories


class _FakeQuery:
    def __init__(self, first=None, rows=None):
        self._first = first
        self._rows = rows or []

    def filter_by(self, **_kwargs):
        return self

    def join(self, *_args):
        return self

    def filter(self, *_args):
        return self

    def first(self):
        return self._first

    def all(self):
        return self._rows


class _FakeDb:
    """First query is the story lookup; the second is the items join."""

    def __init__(self, story, rows):
        self._story = story
        self._rows = rows
        self.commits = 0

    def query(self, *_args):
        if self._story is not None:
            story, self._story = self._story, None
            return _FakeQuery(first=story)
        return _FakeQuery(rows=self._rows)

    def commit(self):
        self.commits += 1


def _clip(item_id, generation_id, start_time_ms, trim_start_ms=0, trim_end_ms=0):
    return SimpleNamespace(
        id=item_id,
        generation_id=generation_id,
        start_time_ms=start_time_ms,
        trim_start_ms=trim_start_ms,
        trim_end_ms=trim_end_ms,
    )


def _split_story_db():
    # A (4s) split at 2s into two halves sharing generation "gen-a",
    # then B (3s) after it, as in the issue.
    gen_a = SimpleNamespace(id="gen-a", duration=4.0)
    gen_b = SimpleNamespace(id="gen-b", duration=3.0)
    rows = [
        (_clip("a1", "gen-a", 0, trim_end_ms=2000), gen_a, "Voice"),
        (_clip("a2", "gen-a", 2000, trim_start_ms=2000), gen_a, "Voice"),
        (_clip("b", "gen-b", 4200), gen_b, "Voice"),
    ]
    return _FakeDb(SimpleNamespace(id="story-1", updated_at=None), rows), rows


@pytest.fixture(autouse=True)
def _detail_is_the_item(monkeypatch):
    monkeypatch.setattr(
        stories,
        "_build_item_detail",
        lambda item, _gen, _name, _db: SimpleNamespace(
            id=item.id, start_time_ms=item.start_time_ms
        ),
    )


@pytest.mark.asyncio
async def test_reorder_moves_both_halves_of_a_split_clip():
    db, rows = _split_story_db()

    updated = await stories.reorder_story_items(
        "story-1", ["gen-b", "gen-a", "gen-a"], db
    )

    assert [(item.id, item.start_time_ms) for item in updated] == [
        ("b", 0),
        ("a1", 3200),
        ("a2", 5400),
    ]
    # No clip left behind at its old time, and nothing overlaps:
    # b 0-3000, a1 3200-5200, a2 5400-7400 (200ms gaps).
    assert sorted(item.start_time_ms for item, _gen, _name in rows) == [0, 3200, 5400]
    assert db.commits == 1


@pytest.mark.asyncio
async def test_reorder_rejects_a_missing_clip():
    db, _rows = _split_story_db()

    # One half of the split is not listed: previously the set comparison
    # accepted this and moved the same half twice.
    updated = await stories.reorder_story_items("story-1", ["gen-b", "gen-a"], db)

    assert updated is None
    assert db.commits == 0
