---
name: transcribe-audio
description: Transcribe audio with Voicebox Whisper via MCP (voicebox_transcribe) or REST (POST /transcribe), and browse/refine capture transcripts. Use for dictation follow-up, file transcription, or subtitle export.
---

# Transcribe audio with Voicebox

Voicebox must be running at `http://127.0.0.1:17493`. Whisper models are downloaded from Voicebox → Models (or `POST /models/download`).

## MCP: `voicebox_transcribe`

```ts
voicebox_transcribe({
  audio_base64?: "<base64>",                 // exactly one of these two
  audio_path?: "/absolute/path/to/file.wav", // loopback callers only
  language?: "en",
  model?: "turbo",                           // base | small | medium | large | turbo
  format?: "text",                           // text | json | srt | vtt
})
```

Returns `{ text, duration, language, model }`.

- `format: "json"` adds timed `segments` (`id`, `start`, `end`, `text`)
- `format: "srt"` or `"vtt"` adds the subtitle string as `subtitles`
- 200 MB size ceiling
- `audio_path` must be absolute; remote callers must use `audio_base64`

If the Whisper model is not downloaded, the tool errors and tells you to download it in Settings → Models.

## REST: `POST /transcribe`

Multipart upload (audio or video; video audio is extracted with ffmpeg):

```bash
curl -X POST http://127.0.0.1:17493/transcribe \
  -F "file=@recording.wav" \
  -F "model=turbo" \
  -F "language=en" \
  -F "timestamps=none" \
  -F "format=json"
```

Form fields:

| Field | Values | Notes |
| --- | --- | --- |
| `file` | `.wav` `.mp3` `.m4a` `.ogg` `.flac` `.aac` `.webm` `.opus` + video | required |
| `language` | optional language code | |
| `model` | `base` `small` `medium` `large` `turbo` | optional; uses server default |
| `timestamps` | `none` (default) `segments` `words` | |
| `format` | `json` (default) `srt` `vtt` `txt` | subtitle formats always use segment times |

## Captures (dictation history)

Dictations, in-app recordings, and uploads land in Captures. Agents can browse them over MCP or REST.

```ts
voicebox_list_captures({ limit?: 20, offset?: 0 })
// → { captures: [...], total }  // limit 1..=200
```

```bash
curl "http://127.0.0.1:17493/captures?limit=20&offset=0"
curl http://127.0.0.1:17493/captures/<capture_id>
curl http://127.0.0.1:17493/captures/<capture_id>/transcript
curl http://127.0.0.1:17493/captures/<capture_id>/audio -o capture.wav
```

### Refine / re-transcribe a capture

```bash
# LLM cleanup of an existing transcript (needs an LLM model downloaded, or a BYO OpenAI-compatible endpoint)
curl -X POST http://127.0.0.1:17493/captures/<capture_id>/refine \
  -H "Content-Type: application/json" \
  -d '{"model_size": "0.6B"}'

# Re-run Whisper with a different size
curl -X POST http://127.0.0.1:17493/captures/<capture_id>/retranscribe \
  -H "Content-Type: application/json" \
  -d '{"model": "turbo"}'
```

## Workflow

1. `voicebox_health` — confirm `capabilities.stt.ready` (and `llm` if refining).
2. Prefer `audio_path` on the same machine; otherwise base64-encode the file for MCP, or multipart-upload via REST.
3. Use `format: "json"` / `srt` / `vtt` when the caller needs timestamps or subtitles.
4. For recent dictations the user already made in the app, start with `voicebox_list_captures` instead of re-uploading.

## Docs

- Dictation: `docs/content/docs/overview/dictation.mdx`
- Recording & transcription: `docs/content/docs/overview/recording-transcription.mdx`
- MCP: `docs/content/docs/overview/mcp-server.mdx`
