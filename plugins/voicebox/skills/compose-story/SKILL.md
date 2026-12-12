---
name: compose-story
description: Build multi-voice Voicebox stories from generated clips via REST (/stories), optionally apply post-processing effects, and export mixed audio. Use for dialogue, narrated scenes, or layered voice compositions. Stories have no MCP tools — REST only.
---

# Compose multi-voice stories

Stories arrange completed generations on a timeline (tracks, trim, volume) and export a mixed audio file. There are **no MCP story tools** — use the REST API at `http://127.0.0.1:17493` while Voicebox is running.

## End-to-end workflow

1. Generate each line with a voice profile (`voicebox_speak` / `POST /speak` / `POST /generate`) and wait until status is complete.
2. Create a story container.
3. Append each generation as a story item (auto-places after the previous item with a 200 ms gap when `start_time_ms` is omitted).
4. Optionally move/trim/volume/split items; optionally apply effects to generations.
5. Export with `GET /stories/{story_id}/export-audio`.

## Create and list stories

```bash
curl -X POST http://127.0.0.1:17493/stories \
  -H "Content-Type: application/json" \
  -d '{"name": "Cold open", "description": "Two-voice intro"}'

curl http://127.0.0.1:17493/stories
curl http://127.0.0.1:17493/stories/<story_id>
```

`StoryCreate` body: `name` (1–100 chars, required), optional `description` (max 500).

## Add generations to the timeline

```bash
curl -X POST http://127.0.0.1:17493/stories/<story_id>/items \
  -H "Content-Type: application/json" \
  -d '{
    "generation_id": "<generation-uuid>",
    "start_time_ms": null,
    "track": 0
  }'
```

Fields:

- `generation_id` — required; must be a completed generation with audio
- `start_time_ms` — optional; omit/`null` to append after the current end (+ 200 ms)
- `track` — optional integer, default `0` (items on different tracks can overlap)

## Arrange items

```bash
# Move one item
curl -X PUT http://127.0.0.1:17493/stories/<story_id>/items/<item_id>/move \
  -H "Content-Type: application/json" \
  -d '{"start_time_ms": 0, "track": 1}'

# Trim (non-destructive)
curl -X PUT http://127.0.0.1:17493/stories/<story_id>/items/<item_id>/trim \
  -H "Content-Type: application/json" \
  -d '{"trim_start_ms": 100, "trim_end_ms": 200}'

# Volume (1.0 = unity)
curl -X PUT http://127.0.0.1:17493/stories/<story_id>/items/<item_id>/volume \
  -H "Content-Type: application/json" \
  -d '{"volume": 0.85}'

# Split / duplicate
curl -X POST http://127.0.0.1:17493/stories/<story_id>/items/<item_id>/split \
  -H "Content-Type: application/json" \
  -d '{"split_time_ms": 1500}'

curl -X POST http://127.0.0.1:17493/stories/<story_id>/items/<item_id>/duplicate

# Remove
curl -X DELETE http://127.0.0.1:17493/stories/<story_id>/items/<item_id>
```

Batch helpers also exist: `PUT .../items/times`, `PUT .../items/reorder`.

## Export

```bash
curl -L -o story.wav "http://127.0.0.1:17493/stories/<story_id>/export-audio"
```

## Optional: post-processing effects

Effects are Pedalboard DSP applied to a generation (creates a new version). List types first:

```bash
curl http://127.0.0.1:17493/effects/available
curl http://127.0.0.1:17493/effects/presets
```

Supported types (from `backend/utils/effects.py`): `chorus`, `reverb`, `delay`, `compressor`, `gain`, `highpass`, `lowpass`, `pitch_shift`.

Apply to a generation:

```bash
curl -X POST http://127.0.0.1:17493/generations/<generation_id>/versions/apply-effects \
  -H "Content-Type: application/json" \
  -d '{
    "effects_chain": [
      {"type": "reverb", "enabled": true, "params": {"room_size": 0.4, "wet_level": 0.25}}
    ],
    "set_as_default": true
  }'
```

You can also pass `effects_chain` on `POST /generate`, or set a default chain on a profile with `PUT /profiles/{id}/effects`.

## Practical recipe: two-speaker dialogue

1. Ensure two profiles exist (`voicebox_list_profiles` / manage-voices skill).
2. For each line, call `voicebox_speak` with the right `profile` and collect `generation_id` after status completes.
3. `POST /stories` then `POST /stories/{id}/items` for each generation in order (same `track: 0` for sequential dialogue, or alternate tracks for overlap).
4. Export audio.

## Docs

- Stories & timeline: `docs/content/docs/developer/stories.mdx`
- Stories editor overview: `docs/content/docs/overview/stories-editor.mdx`
- Effects pipeline: `docs/content/docs/developer/effects-pipeline.mdx`
