---
name: generate-speech
description: Speak text through Voicebox using a voice profile via MCP (voicebox_speak) or REST (POST /speak, POST /generate, OpenAI-compatible /v1/audio/speech). Use when an agent should play speech on the user's speakers or queue a generation.
---

# Generate speech with Voicebox

Voicebox must be running locally. Default base URL: `http://127.0.0.1:17493`. MCP is at `http://127.0.0.1:17493/mcp`.

Prefer MCP when the agent already has the Voicebox MCP server connected. Prefer REST when calling from scripts or non-MCP clients.

## Prerequisites

1. Confirm readiness with MCP `voicebox_health` (or `GET /health`). Check `capabilities.tts.ready` and that a default voice or named profile exists.
2. Resolve a voice with `voicebox_list_profiles` / `voicebox_list_voices`, or rely on the per-client MCP binding (Settings → MCP) / default playback voice.

## MCP: `voicebox_speak`

```ts
voicebox_speak({
  text: "Deploy complete.",
  profile?: "Morgan",       // name or id; else per-client binding → default voice
  engine?: "qwen",          // qwen | qwen_custom_voice | qwen_voice_design | luxtts | chatterbox | chatterbox_turbo | tada | kokoro | omnivoice | zonos3
  personality?: true,       // rewrite via the profile's personality LLM before TTS
  language?: "en",
  model_size?: "1.7B",      // qwen / qwen_custom_voice: 1.7B | 0.6B; tada: 1B | 3B
})
```

Returns `{ generation_id, status, profile, source: "mcp", poll_url }` where `poll_url` is `/generate/{id}/status`.

Notes:

- Markdown in `text` is stripped to speakable plain text before TTS.
- Audio plays on the user's speakers and is saved to Captures / History.
- Persona mode needs `personality: true` **and** a personality prompt on the profile.

## REST alternatives

### Agent speak (mirrors MCP)

```bash
curl -X POST http://127.0.0.1:17493/speak \
  -H "Content-Type: application/json" \
  -H "X-Voicebox-Client-Id: my-agent" \
  -d '{"text": "Deploy complete.", "profile": "Morgan"}'
```

Body fields: `text` (required, max 10000), optional `profile`, `engine`, `personality`, `language`. Response is a `GenerationResponse` with `status: "generating"` and `id` to poll.

### Full generation (needs profile id)

```bash
curl -X POST http://127.0.0.1:17493/generate \
  -H "Content-Type: application/json" \
  -d '{
    "profile_id": "<uuid>",
    "text": "Hello world",
    "language": "en",
    "engine": "qwen",
    "personality": false
  }'
```

`profile_id` is required. Optional: `seed`, `model_size` (`1.7B`|`0.6B`|`1B`|`3B`), `instruct`, `max_chunk_chars`, `crossfade_ms`, `normalize`, `effects_chain`.

### OpenAI-compatible TTS

```bash
curl -X POST http://127.0.0.1:17493/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "tts-1", "voice": "Morgan", "input": "Hello world"}' \
  --output hello.wav
```

`voice` accepts a profile name/id or a built-in engine voice id from `voicebox_list_voices` / `GET /v1/audio/voices` (for example `kokoro:af_heart`).

## Poll and fetch audio

```bash
curl http://127.0.0.1:17493/generate/<id>/status
curl -o out.wav http://127.0.0.1:17493/audio/<id>
```

## Workflow

1. Call `voicebox_health` if unsure the server is ready.
2. List profiles/voices if the user did not name one.
3. Call `voicebox_speak` (or `POST /speak`) with the text.
4. Poll `/generate/{id}/status` until complete when the caller needs the file or confirmation — playback already starts on the machine.

## Docs

- MCP guide: `docs/content/docs/overview/mcp-server.mdx`
- Generating speech: `docs/content/docs/overview/generating-speech.mdx`
