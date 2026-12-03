---
title: "MCP Server"
description: "Let Claude Code, Cursor, Cline, or any MCP-aware agent speak in one of your cloned voices — locally, with no cloud."
---

## Overview

Voicebox ships a built-in **Model Context Protocol** server so local AI
agents can call your Voicebox install directly: speak text in a voice
profile, transcribe audio, and list captures or profiles. The server runs
inside the same process as the rest of Voicebox and is mounted at `/mcp`
over Streamable HTTP.

Agent asks to speak → Voicebox plays audio on your speakers → an on-screen
pill surfaces the voice name for the whole duration so you always see what's
coming out of your machine.

<Callout type="info">
  MCP shipped in **0.5.0** alongside [Dictation](/overview/dictation) and
  [Voice Personalities](/overview/voice-personalities). The design goal is
  "local voice layer for every agent on your machine" — the same app that
  captures your voice can generate a response in any voice profile you've
  cloned.
</Callout>

## Quick install

### Claude Code

```
claude mcp add --transport http voicebox \
  http://127.0.0.1:17493/mcp \
  --header "X-Voicebox-Client-Id: claude-code"
```

### Cursor / Windsurf / VS Code MCP / any HTTP MCP client

Drop this into the client's MCP config (usually `.mcp.json` or a Settings UI):

```json
{
  "mcpServers": {
    "voicebox": {
      "url": "http://127.0.0.1:17493/mcp",
      "headers": { "X-Voicebox-Client-Id": "cursor" }
    }
  }
}
```

Change `cursor` to whatever name you want the binding to show up as in
Voicebox → Settings → MCP. The value is just an identifier for the
per-client voice binding — not a secret, not a credential.

### Clients that only speak stdio

A stdio shim binary `voicebox-mcp` is bundled with the desktop app. Point
the client at that binary's absolute path:

<Tabs items={["macOS", "Windows", "Linux"]}>
  <Tab value="macOS">
  ```json
  {
    "mcpServers": {
      "voicebox": {
        "command": "/Applications/Voicebox.app/Contents/MacOS/voicebox-mcp",
        "env": { "VOICEBOX_CLIENT_ID": "claude-desktop" }
      }
    }
  }
  ```
  </Tab>
  <Tab value="Windows">
  ```json
  {
    "mcpServers": {
      "voicebox": {
        "command": "C:\\Program Files\\Voicebox\\voicebox-mcp.exe",
        "env": { "VOICEBOX_CLIENT_ID": "claude-desktop" }
      }
    }
  }
  ```
  </Tab>
  <Tab value="Linux">
  ```json
  {
    "mcpServers": {
      "voicebox": {
        "command": "/opt/voicebox/voicebox-mcp",
        "env": { "VOICEBOX_CLIENT_ID": "claude-desktop" }
      }
    }
  }
  ```
  </Tab>
</Tabs>

The shim waits up to 30 seconds for the Voicebox backend to come up, then
proxies JSON-RPC from stdio over Streamable HTTP. Voicebox must be running
for the shim to connect.

## Tools

| Tool | Use |
|---|---|
| `voicebox_speak` | Speak text in a voice profile. Returns a `generation_id` to poll. |
| `voicebox_transcribe` | Whisper transcription of base64 audio or an absolute local path. |
| `voicebox_list_captures` | Recent captures with transcripts, paginated. |
| `voicebox_list_profiles` | Available voice profiles (cloned + preset). |
| `voicebox_list_voices` | Every usable voice: saved profiles plus built-in preset voices. |
| `voicebox_list_languages` | Languages, the TTS engines that speak each, and the transcription languages. |
| `voicebox_health` | Version, device and per-capability readiness (TTS, STT, LLM). |
| `voicebox_capabilities` | The capability document from `GET /.well-known/voicebox`. |
| `voicebox_describe_voice` | Preview the attributes Voicebox reads from a voice description. Saves nothing. |
| `voicebox_design_voice` | Create a voice from a text description. |
| `voicebox_clone_voice` | Create a voice from a reference clip. |

The server also exposes one resource, `history://recent`: the last 20
generations, newest first, as JSON (`id`, `profile_name`, `text`,
`language`, `engine`, `duration`, `status`, `error`, `created_at`).

### `voicebox_speak`

```ts
voicebox_speak({
  text: "Deploy complete.",
  profile?: "Morgan",            // name or id; falls back to per-client binding, then default
  engine?: "qwen",               // qwen | qwen_custom_voice | luxtts | chatterbox | chatterbox_turbo | tada | kokoro
  personality?: true,            // rewrite via the profile's personality LLM before TTS; default comes from the per-client binding
  language?: "en",
})
```

Returns:

```json
{
  "generation_id": "…",
  "status": "generating",
  "profile": "Morgan",
  "source": "mcp",
  "poll_url": "/generate/<id>/status"
}
```

- **Plain TTS** — `personality: false` (or omitted + binding default is false). Text is spoken as-is.
- **Persona mode** — `personality: true` and the profile must have a personality prompt set.
  The LLM rewrites the text in character before TTS. See [Voice Personalities](/overview/voice-personalities).

### `voicebox_transcribe`

```ts
voicebox_transcribe({
  audio_base64?: "<base64>",    // exactly one of these two
  audio_path?: "/absolute/path/to/file.wav",
  language?: "en",
  model?: "turbo",              // base | small | medium | large | turbo
  format?: "text",              // text | json | srt | vtt
})
```

Returns `{ text, duration, language, model }`. `format: "json"` adds timed
`segments` (`id`, `start`, `end`, `text`); `srt` and `vtt` add the subtitle
file as `subtitles`. 200 MB ceiling on either path.

### `voicebox_list_captures`

`{ limit?: 20, offset?: 0 }` → `{ captures: [...], total }`. `limit` is
clamped to `1..=200`.

### `voicebox_list_profiles`

No args → `{ profiles: [{ id, name, voice_type, language, has_personality }] }`.

### `voicebox_list_voices`

`{ engine?: "kokoro", kind?: "cloned" | "designed" | "preset" }` →
`{ voices: [...], total }`. Each voice has the same fields as
[`GET /v1/audio/voices`](#voices): `id`, `name`, `language`, `engine`,
`kind` and `source`. Every `id` works as `voice` in `POST /v1/audio/speech`;
saved profiles (`source: "profile"`) also work as `profile` in
`voicebox_speak`. Built-in entries (`source: "engine"`) don't: save one as a
preset profile in Voicebox first to speak it over MCP.

### `voicebox_list_languages`

No args → `{ languages: [{ code, name, engines }], profile_languages, transcription_languages }`.
`profile_languages` are the codes `voicebox_design_voice` and
`voicebox_clone_voice` accept.

### `voicebox_health`

No args. Returns `status`, `version`, `device` (`backend`, `variant`,
`gpu_available`, `gpu_type`, `gpu_warning`), and `capabilities` with one
entry each for `tts`, `stt` and `llm`:

```json
{ "ready": true, "downloaded": ["kokoro"], "loaded": ["kokoro"], "downloading": [], "unavailable": {}, "hint": null }
```

`hint` says what to download when `ready` is false. `voices` reports the
number of saved profiles and `default_voice`, the voice `voicebox_speak`
uses for this client when `profile` is omitted.

### `voicebox_capabilities`

No args → the same document as [`GET /.well-known/voicebox`](#capability-discovery).

### `voicebox_describe_voice`

```ts
voicebox_describe_voice({ description: "A warm, gravelly older man with a slow Scottish lilt." })
```

Returns `{ description, attributes: { gender, age, pitch, pace, accent, tone }, tips, engine, saved: false }`.
`tips` suggests what to add when the description leaves out who is
speaking, their age or a quality of the voice. The design engine reads the
whole description; the attributes are a preview.

### `voicebox_design_voice`

```ts
voicebox_design_voice({ name: "Narrator", description: "A calm, deep middle-aged woman.", language?: "en" })
```

Saves a designed voice profile and returns `{ id, name, language, engine, kind, attributes, tips }`.
Speaking with it needs the Qwen VoiceDesign model downloaded.

### `voicebox_clone_voice`

```ts
voicebox_clone_voice({
  name: "Sam",
  audio_base64?: "<base64>",           // exactly one of these two
  audio_path?: "/absolute/clip.wav",   // loopback callers only
  ref_text?: "What the clip says.",    // omitted: Whisper transcribes the clip
  language?: "en",
})
```

Saves a cloned voice profile from a 2 to 30 second clip (50 MB cap) and
returns `{ id, name, language, engine, kind, sample_id, reference_text, reference_text_transcribed }`.
If the clip is rejected, no profile is left behind.

### Tool errors

The original four tools report errors as plain text. The tools added in
0.8.0 return the same `{"error": {"message", "type", "param", "code"}}` JSON
as the [OpenAI-compatible routes](#errors), so an agent can branch on `code`:
`name_taken`, `invalid_name`, `unsupported_language`,
`invalid_description`, `invalid_audio_input`, `audio_path_not_allowed`,
`file_not_found`, `file_too_large`, `invalid_audio`, `invalid_ref_text`,
`model_not_downloaded`, `transcription_failed`, `sample_save_failed` and
`engine_not_found`.

## Voice resolution

Every call to `voicebox_speak` (and `POST /speak`) resolves the voice profile
in this order:

<Steps>
  <Step title="Explicit `profile` arg">
    Passed as a name (case-insensitive) or id. If the name/id doesn't match,
    the call errors — the server doesn't silently fall back.
  </Step>
  <Step title="Per-client binding">
    Looked up by the `X-Voicebox-Client-Id` header. Managed in
    **Voicebox → Settings → MCP**. Lets you pin Claude Code to Morgan,
    Cursor to Scarlett, etc.
  </Step>
  <Step title="Global default">
    `capture_settings.default_playback_voice_id` — same default voice the
    Captures tab's "Play as voice" action uses.
  </Step>
</Steps>

If none of the three produce a profile the tool returns a helpful error
pointing at Settings.

## Per-client bindings

Voicebox → Settings → MCP shows one row per `client_id` Voicebox has heard
from, plus the config snippets you can copy into each agent. Each row
carries:

| Field | Purpose |
|---|---|
| `label` | Display name in the Settings UI (e.g. "Claude Code"). |
| `profile_id` | The voice this client uses when `profile` isn't passed. |
| `default_engine` | Override the TTS engine for this client. |
| `default_personality` | When true, `voicebox_speak` routes through the profile's personality LLM (rewrite) by default. |
| `last_seen_at` | Last time the server saw a request from this client. |

`last_seen_at` is stamped automatically by middleware on every `/mcp/*`
request — useful when you're not sure whether your config took.

## The speaking pill

Every agent-initiated speak surfaces the floating pill the same way
[Dictation](/overview/dictation) does, in a new `Speaking` state showing the
profile name and an elapsed timer. The pill is intentionally unmissable —
silent background TTS is a trust hazard, so Voicebox always shows what's
being spoken and in what voice.

Behind the scenes, the backend broadcasts `speak-start` and `speak-end`
events on `GET /events/speak`, which `DictateWindow` subscribes to via SSE.
The pill overrides the capture session when both would render — you can't
hear two pills at once.

## Non-MCP REST surface

`POST /speak` is a thin wrapper on the same code path for callers that
don't speak MCP — shell scripts, ACP, A2A, GitHub Actions, whatever.

```bash
curl -X POST http://127.0.0.1:17493/speak \
  -H 'Content-Type: application/json' \
  -H 'X-Voicebox-Client-Id: ci' \
  -d '{"text":"Build complete.","profile":"Morgan"}'
```

Body fields match the MCP tool: `text`, optional `profile`, `engine`,
`personality`, `language`. Returns a `GenerationResponse` — the same shape as
`POST /generate`.

## OpenAI-compatible API

Voicebox also answers OpenAI's audio API under `/v1`: `POST /v1/audio/speech`,
`POST /v1/audio/transcriptions`, `GET /v1/audio/voices` and `GET /v1/models`.
Anything already built against OpenAI TTS or Whisper (the
official `openai` SDKs, Open WebUI, Home Assistant, SillyTavern, shell
scripts) runs locally and offline by changing only the base URL. Voicebox
has no API keys: pass any non-empty string, the `Authorization` header is
ignored.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:17493/v1", api_key="voicebox")

audio = client.audio.speech.create(
    model="tts-1",          # or a Voicebox engine: "qwen", "chatterbox", "kokoro"...
    voice="Morgan",         # a Voicebox voice profile, by name or id
    input="Build complete.",
    response_format="mp3",
)
audio.write_to_file("build.mp3")
```

```bash
curl -X POST http://127.0.0.1:17493/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts-1","voice":"Morgan","input":"Build complete."}' \
  --output build.wav
```

How the OpenAI fields map onto Voicebox:

| Field | Meaning in Voicebox |
| --- | --- |
| `voice` | A voice profile, by name (case-insensitive) or id, or a built-in preset voice as `<engine>:<voice_id>` (for example `kokoro:af_heart`). `GET /v1/audio/voices` lists every accepted id. Omit it and the [voice resolution](#voice-resolution) chain applies: the `X-Voicebox-Client-Id` binding, then the default playback voice. OpenAI's own voice names (`alloy`, `nova`...) are not mapped; an unknown voice is an error, never a silent fallback. |
| `model` | A TTS engine (`qwen`, `qwen_custom_voice`, `luxtts`, `chatterbox`, `chatterbox_turbo`, `tada`, `kokoro`) or a model variant such as `qwen-tts-0.6B`. OpenAI's own ids `tts-1`, `tts-1-hd` and `gpt-4o-mini-tts` are accepted as aliases for "the engine configured on the profile", so unchanged client code works. `GET /v1/models` lists every accepted id. The model must already be downloaded (Voicebox → Models). |
| `input` | The text to speak, up to 10,000 characters, in the profile's language. Long text is chunked at sentence boundaries like the rest of Voicebox. |
| `response_format` | `wav` (default), `mp3`, `flac`, `opus`, `pcm` (raw 16-bit little-endian mono at 24 kHz, as OpenAI defines it; engines running at another rate are resampled) and `aac` (requires `ffmpeg` on the server's PATH). |
| `speed` | `0.25`–`4.0`. Applied as a pitch-preserving time stretch after synthesis. |
| `instructions` | Forwarded as the engine's instruct prompt where supported (Qwen). |

The profile's effects chain is applied and the output is loudness-normalized,
exactly as in the app. The response is the finished audio in one body (no
chunked streaming yet); nothing is written to generation history.

### Voices

`GET /v1/audio/voices` returns `{"object": "list", "data": [...]}`: saved
voice profiles first (newest first), then every built-in preset voice. Each
entry has `id`, `name`, `language`, `engine` (the engine a request with
`model: "tts-1"` uses), `kind` (`cloned`, `designed` or `preset`) and
`source` (`profile` or `engine`). Every `id` is a valid `voice` for
`POST /v1/audio/speech`.

```python
voices = client.get("/audio/voices", cast_to=object)["data"]
```

### Transcriptions

`POST /v1/audio/transcriptions` follows OpenAI's multipart contract and
runs on the local Whisper:

```python
with open("note.m4a", "rb") as f:
    result = client.audio.transcriptions.create(model="whisper-1", file=f)
print(result.text)
```

```bash
curl http://127.0.0.1:17493/v1/audio/transcriptions \
  -F file=@note.m4a -F model=whisper-1 -F response_format=srt
```

| Field | Meaning in Voicebox |
| --- | --- |
| `file` | The audio: `wav`, `mp3`, `m4a`, `ogg`, `flac`, `aac`, `webm`, `opus`, `mp4`, `mpeg` or `mpga`, up to 200 MB. |
| `model` | `whisper-1`, `gpt-4o-transcribe` and `gpt-4o-mini-transcribe` use the Whisper size set in Voicebox. `base`, `small`, `medium`, `large` and `turbo` (or `whisper-<size>`) pick one. The model must already be downloaded. |
| `language` | Optional ISO-639-1 code (`en`, `de`...). Omit it and Whisper detects the language. |
| `response_format` | `json` (default, `{"text"}`), `text`, `srt`, `vtt` or `verbose_json`. Voicebox's Whisper returns text without timestamps, so `srt`, `vtt` and `verbose_json` carry one cue or segment that spans the whole clip. |
| `prompt`, `temperature`, `timestamp_granularities[]` | Accepted and ignored. |

### Capability discovery

`GET /.well-known/voicebox` returns one JSON document that describes this
server, so an agent can configure itself without probing routes:

```json
{
  "schema_version": 1,
  "name": "Voicebox",
  "version": "0.8.0",
  "base_url": "http://127.0.0.1:17493",
  "auth": { "mode": "none", "description": "..." },
  "openai": { "base_url": "http://127.0.0.1:17493/v1", "endpoints": [...], "error_format": "openai" },
  "mcp": { "url": "http://127.0.0.1:17493/mcp", "transport": "streamable-http", "stdio_shim": "voicebox-mcp", "client_id_header": "X-Voicebox-Client-Id" },
  "speech": { "models": [...], "response_formats": ["pcm", "wav", "mp3", ...], "voice_id_formats": [...] },
  "transcription": { "models": [...], "response_formats": ["json", "text", "srt", "vtt", "verbose_json"], "input_formats": [...], "timestamps": false }
}
```

`response_formats` lists only what this server can produce: `aac` appears
only when `ffmpeg` is on the PATH.

### Errors

Every response under `/v1`, including unknown paths, wrong methods,
malformed bodies and unexpected server errors, uses OpenAI's
`{"error": {"message", "type", "param", "code"}}` body, so SDK exceptions
carry the reason. Messages name the valid choices: an unknown model lists
every model id, an unknown voice lists the saved voices, and an unknown path
lists the `/v1` endpoints. Codes include `voice_not_found`,
`voice_required`, `model_not_found`, `model_not_downloaded`,
`engine_not_compatible`, `unsupported_format`, `missing_file`,
`missing_model`, `unsupported_file`, `unsupported_language`,
`invalid_audio`, `empty_file`, `file_too_large`, `unknown_url`,
`method_not_allowed`, `forbidden_host` and `forbidden_origin`.
Validation problems come back as `400`, not FastAPI's `422`. Routes outside
`/v1` keep FastAPI's `{"detail": ...}` body.

<Callout type="warn">
  These endpoints share the rest of the API's trust boundary: no auth,
  localhost by default. If you expose Voicebox on a network for a tool like
  Open WebUI, see [Remote Mode](/overview/remote-mode) and keep it behind a
  firewall or VPN.
</Callout>

## Debugging

Use the MCP Inspector to poke tools directly without plumbing through an
agent:

```
npx @modelcontextprotocol/inspector http://127.0.0.1:17493/mcp
```

Start with `voicebox_list_profiles` to confirm wiring, then
`voicebox_speak` for end-to-end — you should hear audio and see the
generation land in the Captures tab.

<Callout type="info">
  If an agent can't reach the server, the first thing to check is that
  Voicebox is running — the backend only listens while the desktop app is
  open. The stdio shim surfaces this as a JSON-RPC error on the client
  side after its 30-second health-wait window elapses.
</Callout>

## Security

- **Localhost only.** The server binds to `127.0.0.1`. If you ever point
  Voicebox at a non-loopback interface (e.g. remote-mode over a trusted
  network), add a bearer token — it's on the roadmap but not in 0.5.0.
- **No auth today.** Any process that can connect to your loopback can
  call MCP. That's the same trust boundary as the rest of Voicebox's REST
  API and is appropriate for a single-user local tool.
- **`audio_path` reads are unrestricted** against the same trust
  boundary. If you're scripting against a shared host, prefer
  `audio_base64` so you don't have to think about path sandboxing.
- **Voice cloning consent applies.** See [Voice Cloning](/overview/voice-cloning#limitations)
  — an agent being able to call `voicebox_speak` in someone's voice
  doesn't change the ethics of whose voices you clone.

## Implementation notes

- **Transport:** Streamable HTTP (Nov-2025 MCP spec, post-SSE). Claude
  Code, Cursor, Windsurf, and VS Code MCP extensions all support it.
- **Package naming:** the backend package is `backend/mcp_server/`, not
  `mcp`, to avoid shadowing the PyPI `mcp` package FastMCP imports
  internally.
- **Dependencies:** `fastmcp>=3.0,<4.0`, `sse-starlette>=2.0`.
- **Lifespan:** mounting FastMCP requires the `lifespan=` kwarg on
  `FastAPI()` — the startup/shutdown event decorators are incompatible
  with FastMCP's Streamable HTTP session manager. The Voicebox app.py
  composes both into one async context manager.

For the full developer-facing tour of the code layout, see
`backend/mcp_server/README.md` in the repo.

## Next steps

<Cards>
  <Card title="Voice Personalities" href="/overview/voice-personalities">
    Persona mode (`personality: true`) for agents that should
    transform text in-character before speaking.
  </Card>
  <Card title="Dictation" href="/overview/dictation">
    The pill that surfaces agent speech is the same one that surfaces
    your dictations — one mental model for both directions of the loop.
  </Card>
  <Card title="Captures" href="/overview/captures">
    Every agent-initiated speak lands in the Captures tab with its
    generated audio — replay, download, repurpose.
  </Card>
</Cards>
