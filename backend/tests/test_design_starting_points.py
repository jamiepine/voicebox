"""Starting points for designed voices, and the describe route the app uses to
show what Voicebox reads from a description. Nothing here loads a model."""

import itertools

import httpx
import pytest
from fastapi import FastAPI

from backend.routes import profiles as profile_routes
from backend.services.voice_design import STARTING_POINTS, describe_voice, starting_points

ATTRIBUTES = ("gender", "age", "pitch", "pace", "accent")


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(profile_routes.router)
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://voicebox.test")


def test_ten_to_fourteen_unique_starting_points():
    ids = [point_id for point_id, _ in STARTING_POINTS]
    assert 10 <= len(ids) <= 14
    assert len(set(ids)) == len(ids)
    assert len({description for _, description in STARTING_POINTS}) == len(ids)


def test_every_starting_point_reads_age_pace_and_accent():
    for point in starting_points():
        attrs = point["attributes"]
        assert attrs["age"], point["id"]
        assert attrs["pace"], point["id"]
        assert attrs["accent"], point["id"]
        assert attrs["tone"], point["id"]


def test_starting_points_differ_in_at_least_two_attributes():
    points = starting_points()
    for a, b in itertools.combinations(points, 2):
        differing = sum(a["attributes"][k] != b["attributes"][k] for k in ATTRIBUTES)
        assert differing >= 2, f"{a['id']} and {b['id']} read too much alike"


def test_starting_point_attributes_are_read_from_its_description():
    for point, (_, description) in zip(starting_points(), STARTING_POINTS):
        assert point["description"] == description
        assert point["attributes"] == describe_voice(description)["attributes"]


async def test_starting_points_route(client):
    async with client:
        resp = await client.get("/profiles/design/starting-points")
    assert resp.status_code == 200
    body = resp.json()["starting_points"]
    assert [p["id"] for p in body] == [point_id for point_id, _ in STARTING_POINTS]


async def test_describe_route_reads_edited_text(client):
    async with client:
        resp = await client.post(
            "/profiles/design/describe",
            json={"description": "A young woman with a high voice, speaking quickly with a Welsh accent."},
        )
    assert resp.status_code == 200
    attrs = resp.json()["attributes"]
    assert attrs == {
        "gender": "female",
        "age": "young adult",
        "pitch": "high",
        "pace": "fast",
        "accent": "welsh",
        "tone": [],
    }


async def test_describe_route_rejects_empty_text(client):
    async with client:
        resp = await client.post("/profiles/design/describe", json={"description": "   "})
    assert resp.status_code == 400
    assert "empty" in resp.json()["detail"]



def test_every_parsed_value_has_a_label_in_every_locale():
    import json
    from pathlib import Path

    from backend.services import voice_design

    def key(value: str) -> str:
        return value.replace(" ", "_").replace("-", "_")

    values = {key(label) for table in (voice_design._GENDER, voice_design._AGE, voice_design._PITCH, voice_design._PACE) for label, _ in table}
    values |= {key(accent) for accent in voice_design._ACCENTS}
    tones = {key(tone) for tone in voice_design._TONES}
    locales = Path(__file__).resolve().parents[2] / "app" / "src" / "i18n" / "locales"
    for path in sorted(locales.glob("*/translation.json")):
        details = json.loads(path.read_text(encoding="utf-8"))["profileForm"]["design"]["details"]
        assert values <= details["values"].keys(), (path.parent.name, values - details["values"].keys())
        assert tones <= details["tones"].keys(), (path.parent.name, tones - details["tones"].keys())
