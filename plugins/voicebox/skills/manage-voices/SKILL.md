---
name: manage-voices
description: Create, clone, design, and list Voicebox voice profiles via MCP tools and REST (/profiles). Use when the user wants a new voice, needs to inspect available voices, or prepare a profile for speech generation.
---

# Manage Voicebox voice profiles

Voicebox must be running at `http://127.0.0.1:17493`. Prefer MCP tools when connected; REST is equivalent for scripts.

## List voices

### MCP

- `voicebox_list_profiles()` → `{ profiles: [{ id, name, voice_type, language, has_personality }] }`
- `voicebox_list_voices({ engine?, kind? })` → saved profiles **plus** built-in preset voices  
  - `kind`: `cloned` | `designed` | `preset`  
  - Entries with `source: "profile"` work as `profile` in `voicebox_speak`  
  - Built-in `source: "engine"` ids (for example `kokoro:af_heart`) work as `voice` in `POST /v1/audio/speech` only until saved as a preset profile in the app
- `voicebox_list_languages()` → languages, engines per language, `profile_languages`, Whisper transcription languages
- `voicebox_health()` → readiness and the default voice used when no profile is passed

### REST

```bash
curl http://127.0.0.1:17493/profiles
curl http://127.0.0.1:17493/profiles/<profile_id>
curl http://127.0.0.1:17493/.well-known/voicebox
```

## Design a voice from a description (no audio)

Needs the Qwen VoiceDesign model downloaded (Voicebox → Models).

```ts
// Preview only — saves nothing
voicebox_describe_voice({ description: "warm gravelly older man, slow Scottish lilt" })

// Create and save a designed profile
voicebox_design_voice({
  name: "Duncan",
  description: "warm gravelly older man, slow Scottish lilt",
  language: "en",   // must be in profile_languages from voicebox_list_languages
})
```

REST equivalents:

```bash
curl -X POST http://127.0.0.1:17493/profiles/design/describe \
  -H "Content-Type: application/json" \
  -d '{"description": "warm gravelly older man, slow Scottish lilt"}'

curl -X POST http://127.0.0.1:17493/profiles \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Duncan",
    "language": "en",
    "voice_type": "designed",
    "design_prompt": "warm gravelly older man, slow Scottish lilt"
  }'
```

`voicebox_design_voice` runs description parsing first and stores the cleaned prompt. Use the returned `name` with `voicebox_speak(profile=...)`.

## Clone a voice from a reference clip

Best results: clean **5–30 second** clip of one speaker.

```ts
voicebox_clone_voice({
  name: "Morgan",
  audio_path: "/absolute/path/to/clip.wav",  // loopback only; or pass audio_base64 instead
  // audio_base64?: "<base64 bytes>",
  ref_text?: "Exact words spoken in the clip", // omit to let Whisper transcribe
  language: "en",
})
```

Rules verified in source:

- Pass **exactly one** of `audio_base64` or `audio_path`
- `audio_path` must be absolute and is only allowed for loopback callers
- Clip size cap: 50 MB
- `ref_text` max 1000 characters; if omitted, Whisper must already be downloaded
- Name must be unique (1–100 characters)

REST clone path (two steps):

```bash
# 1. Create cloned profile
curl -X POST http://127.0.0.1:17493/profiles \
  -H "Content-Type: application/json" \
  -d '{"name": "Morgan", "language": "en", "voice_type": "cloned"}'

# 2. Attach sample (multipart: file + reference_text)
curl -X POST http://127.0.0.1:17493/profiles/<profile_id>/samples \
  -F "file=@clip.wav" \
  -F "reference_text=Exact words spoken in the clip"
```

## Update profile metadata / personality

```bash
curl -X PUT http://127.0.0.1:17493/profiles/<profile_id> \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Morgan",
    "language": "en",
    "personality": "Dry wit. Short sentences. Never apologizes."
  }'
```

With a personality set, agents can pass `personality: true` to `voicebox_speak` to rewrite text in character before TTS.

## Delete

```bash
curl -X DELETE http://127.0.0.1:17493/profiles/<profile_id>
```

## Workflow

1. `voicebox_health` — ensure TTS (and STT if cloning without `ref_text`) is ready.
2. `voicebox_list_voices` / `voicebox_list_profiles` — avoid duplicate names; reuse existing voices when possible.
3. Design **or** clone — not both for the same request.
4. Verify with `voicebox_speak({ text: "Testing one two three.", profile: "<name>" })`.

## Docs

- Creating profiles: `docs/content/docs/overview/creating-voice-profiles.mdx`
- Voice cloning: `docs/content/docs/overview/voice-cloning.mdx`
- MCP tools: `docs/content/docs/overview/mcp-server.mdx`
