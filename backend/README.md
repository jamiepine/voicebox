# Voicebox Backend

FastAPI server powering voice cloning, speech generation, and audio processing. Runs locally as a Tauri sidecar or standalone via `python -m backend.main`.

## Running

```bash
# Via justfile (recommended)
just dev:server

# Standalone
python -m backend.main --host 127.0.0.1 --port 17493

# With custom data directory
python -m backend.main --data-dir /path/to/data
```

The server auto-initializes the SQLite database on first startup. Models are downloaded from HuggingFace on first use.

### Running headless

To keep the server running without the desktop app, for example as a macOS LaunchAgent that starts at login, save this as `~/Library/LaunchAgents/local.voicebox.headless.plist` and replace `YOU` with your username:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>local.voicebox.headless</string>
  <key>ProgramArguments</key>
  <array>
    <string>/Applications/Voicebox.app/Contents/MacOS/voicebox-server</string>
    <string>--data-dir</string><string>/Users/YOU/Library/Application Support/sh.voicebox.app</string>
    <string>--host</string><string>127.0.0.1</string>
    <string>--port</string><string>17493</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>/Users/YOU/Library/Logs/voicebox-server.log</string>
  <key>StandardErrorPath</key><string>/Users/YOU/Library/Logs/voicebox-server.log</string>
</dict>
</plist>
```

Quit the app and make sure nothing is listening on the port (`lsof -nP -iTCP:17493 -sTCP:LISTEN`), because `KeepAlive` keeps retrying a failed bind. Then:

```bash
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.voicebox.headless.plist
curl http://127.0.0.1:17493/health                               # check it is up
launchctl kickstart -k gui/$(id -u)/local.voicebox.headless       # restart
launchctl bootout gui/$(id -u)/local.voicebox.headless            # stop
```

Run one server per data directory: do not open the desktop app or start a second copy while this one is running.

## Architecture

```
backend/
  app.py                  # FastAPI app factory, CORS, lifecycle events
  main.py                 # Entry point (imports app, runs uvicorn)
  config.py               # Data directory paths and configuration
  models.py               # Pydantic request/response schemas
  server.py               # Tauri sidecar launcher, parent-pid watchdog

  routes/                 # Thin HTTP handlers — validation, delegation, response formatting
  services/               # Business logic, CRUD, orchestration
  backends/               # TTS/STT engine implementations (MLX, PyTorch, etc.)
  database/               # ORM models, session management, migrations, seed data
  utils/                  # Shared utilities (audio, effects, caching, progress tracking)
```

### Request flow

```
HTTP request
  -> routes/        (validate input, parse params)
  -> services/      (business logic, database queries, orchestration)
  -> backends/      (TTS/STT inference)
  -> utils/         (audio processing, effects, caching)
```

Route handlers are intentionally thin. They validate input, delegate to a service function, and format the response. All business logic lives in `services/`.

### Key modules

**services/generation.py** -- Single `run_generation()` function that handles all three generation modes (generate, retry, regenerate). Manages model loading, voice prompt creation, chunked inference, normalization, effects, and version persistence.

**services/task_queue.py** -- Serial generation queue. Ensures only one GPU inference runs at a time. Background tasks are tracked to prevent garbage collection.

**backends/__init__.py** -- Protocol definitions (`TTSBackend`, `STTBackend`), model config registry, and factory functions. Adding a new engine means implementing the protocol and registering a config entry.

**backends/base.py** -- Shared utilities used across all engine implementations: HuggingFace cache checks, device detection, voice prompt combination, progress tracking.

**database/** -- SQLAlchemy ORM models with a re-exporting `__init__.py` for backward compatibility. Migrations run automatically on startup.

### Backend selection

The server detects the best inference backend at startup:

| Platform | Backend | Acceleration |
|----------|---------|-------------|
| macOS (Apple Silicon) | MLX | Metal / Neural Engine |
| Windows / Linux (NVIDIA) | PyTorch | CUDA |
| Linux (AMD) | PyTorch | ROCm |
| Intel Arc | PyTorch | XPU (from source only; not in the installers) |
| Windows (any GPU) | PyTorch | DirectML (from source only; not in the installers) |
| Any | PyTorch | CPU fallback |

Detection is handled by `utils/platform_detect.py`. Both backends implement the same `TTSBackend` protocol, so the API layer is engine-agnostic.

## API

90 endpoints organized by domain. Full interactive documentation available at `http://localhost:17493/docs` when the server is running.

| Domain | Prefix | Description |
|--------|--------|-------------|
| Health | `/`, `/health` | Server status, GPU info, filesystem checks |
| Profiles | `/profiles` | Voice profile CRUD, samples, avatars, import/export |
| Channels | `/channels` | Audio channel management and voice assignment |
| Generation | `/generate` | TTS generation, retry, regenerate, status SSE |
| History | `/history` | Generation history, search, favorites, export |
| Transcription | `/transcribe` | Whisper-based audio-to-text, with optional `timestamps` (`segments`, `words`) and `format` (`json`, `srt`, `vtt`, `txt`) |
| Captures | `/captures` | Dictations, recordings and uploads with their transcripts; `GET /captures/{id}/transcript?format=json\|srt\|vtt\|txt` returns the timed transcript or subtitles |
| Stories | `/stories` | Multi-track timeline editor, audio export |
| Effects | `/effects` | Effect presets, preview, version management |
| Audio | `/audio`, `/samples` | Audio file serving |
| Models | `/models` | Load, unload, download, migrate, status |
| Tasks | `/tasks`, `/cache` | Active task tracking, cache management |
| CUDA | `/backend/cuda-*` | CUDA binary download and management |
| Dubbing | `/dub` | Dub projects, their lines and jobs, media for the player, progress SSE (see below) |

### Quick examples

```bash
# Generate speech
curl -X POST http://localhost:17493/generate \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello world", "profile_id": "...", "language": "en"}'

# List profiles
curl http://localhost:17493/profiles

# Stream generation status (SSE)
curl http://localhost:17493/generate/{id}/status

# Transcribe to SRT subtitles
curl -X POST http://localhost:17493/transcribe -F file=@clip.wav -F format=srt

# Export a capture's transcript as WebVTT
curl "http://localhost:17493/captures/{id}/transcript?format=vtt"
```

### Voice design

| Method | Path | Body | Returns |
|--------|------|------|---------|
| `GET` | `/profiles/design/starting-points` | none | `{"starting_points": [{"id", "description", "attributes", "tips"}]}`, the starting points the Describe a voice form offers |
| `POST` | `/profiles/design/describe` | `{"description": string}` (at most 2000 characters) | `{"description", "attributes": {"gender", "age", "pitch", "pace", "accent", "tone"}, "tips": [...]}`, what Voicebox reads from the description. Unset attributes are `null`; `tone` is a list. Empty or whitespace-only text returns 400 |

### Engine capabilities

`GET /engines` returns `{"engines": [...]}` with one entry per TTS engine: `engine`, `display_name`, `models` (each with `model_name`, `display_name`, `model_size` and its `languages`), `instruct` (whether it follows delivery instructions), `instruct_style`, `paralinguistic_tags` (tags it performs rather than reads aloud), `voice_types` (`cloned`, `preset`, `designed`) and `unavailable_reason`. The app uses it to show only the controls the selected model supports.

`POST /generate` rejects controls the selected model would ignore with a 400 that names the fix: `instruct` on a model that doesn't follow instructions, a `language` the model size doesn't list, or `personality` on a profile without one. Generation history entries include `sample_rate` (Hz) for takes rendered after this column was added.

### Dubbing

A dub project holds one source file, its lines, and a translation and take per target language. Long work runs as a job: creating a project and every call that starts work return at once with the job, and the client follows `GET /dub/jobs/{id}` or the `GET /dub/events` SSE stream (event `job`, data is the job). Edits (PATCH on a project or its lines) are synchronous and return the updated project or lines. Jobs run one at a time and survive a restart as `interrupted`; `POST /dub/jobs/{id}/resume` continues from the step they stopped in.

| Method | Path | Body | Returns |
|--------|------|------|---------|
| `GET` | `/dub/capabilities` | none | What dubbing can do here: ffmpeg, speech recognition, background separation, speaker detection (not yet), registered stages |
| `POST` | `/dub/projects` | JSON `{"path", "target_languages", "consent": true, "source_language"?, "options"?, "copy_source"?, "auto_generate"?}`, or multipart `file` + `payload` (the same JSON without `path`; uploads up to 8 GB, subtitles up to 5 MB) | `{"project", "job"}`; the job is the analysis. `consent` must be true |
| `GET` | `/dub/projects` | none | `{"projects": [...]}`, newest first |
| `GET` `PATCH` `DELETE` | `/dub/projects/{id}` | PATCH: `name`, `source_language`, `target_languages`, `options`, `glossary`, or `source_path` to relink a moved source (must be the same file) | The project with languages, speakers, recent jobs and warnings |
| `GET` `PATCH` | `/dub/projects/{id}/lines` | PATCH: `{"language"?, "edits": [{"id", "source_text"?, "translation"?, "start"?, "end"?, "locked"?, "direction"?, ...}]}` | Lines with their translation, take and fit state, and issues |
| `POST` | `/dub/projects/{id}/subtitles` | `{"text", "role": "source", "force"?, "preview"?}` | Replaces the lines with the cues (skips transcription). 409 while analysis runs or, without `force`, when translations exist. `preview` changes nothing and returns `{"lines", "replaces", "translations"}` |
| `POST` | `/dub/projects/{id}/subtitles` | `{"text", "role": "target", "language", "preview"?}` | Maps a target-language SRT or VTT onto the lines by time, as `paste` does, with origin `srt` |
| `POST` | `/dub/projects/{id}/translate` | `{"language", "line_ids"?, "overwrite"?, "glossary"?}` | The job. Translates untranslated lines (or `line_ids`) with the configured LLM, or the built-in Qwen3 when none is set; `result.translate` has `done`, `failed`, `skipped` (lines edited or locked while it ran) and `origin` |
| `POST` | `/dub/projects/{id}/shorten` | `{"language", "line_ids"}` (at least one id) | The job. Puts a shorter version in each row's `suggestion`, asked to fit the slot budget and kept only when shorter than the current text; accept it with a lines PATCH `accept_suggestion` |
| `POST` | `/dub/projects/{id}/paste` | `{"language", "text", "preview"?}` | Maps pasted SRT/VTT (each cue goes to the line it overlaps most), numbered lines (`3. text`) or plain lines in order. `preview` defaults to true and saves nothing; rows carry `matched` and `applies` (false for locked lines). With `"preview": false` returns the same plus `applied`, and `skipped` for lines locked or edited after the preview was computed |
| `GET` | `/dub/models` | none | Dubbing models (background separation) with size, licence, credit and install state |
| `POST` `DELETE` | `/dub/models/{name}/install`, `/dub/models/{name}` | none | Starts the download (progress on `/tasks`), or removes it. Installs are checksum-verified |
| `POST` | `/dub/projects/{id}/generate` | `{"language", "scope"?: "stale" \| "all", "line_ids"?}` | The job. Voices lines whose take is missing or out of date (its text, voice, engine or direction changed), fits them to their slots and refreshes the mix. Never downloads a voice model: a missing one fails with `model_missing` and an `install_model` action |
| `GET` | `/dub/projects/{id}/plan?lang=` | none | Dry run of Generate: `line_ids` to voice, how many takes are reused, and open issues |
| `GET` `PATCH` | `/dub/projects/{id}/speakers`, `/dub/projects/{id}/speakers/{speaker_id}` | PATCH: `name`, `voice_mode` (`clone` or `library`), `profile_id`, `gain_db` | The cast. `POST .../save-voice` with `{"name"}` keeps a speaker's hidden clone as a library voice |
| `POST` | `/dub/projects/{id}/export` | `{"format": "mp4" \| "wav" \| "srt" \| "vtt" \| "txt", "language"?, "output_path"?, "overwrite"?, "include_original"?, "original_only"?, "skip_missing"?, "text"?, "speaker_prefix"?}` | `{"export", "job"}`. Text formats are written at once (`job` is null); MP4 and WAV run as a job, so poll `GET /dub/jobs/{job_id}` until it is `done` and read `result.path`. Lines with no take, or a take that no longer matches the text, fail the job with `missing_takes` unless `skip_missing` is set. Without `overwrite` an existing file is never replaced, including one created while the job rendered (409 `exists`, or the job fails with `exists`) |
| `GET` | `/dub/exports/{export_id}`, `/dub/exports/{export_id}/file` | none | An export record, and its file as a download |
| `GET` | `/dub/projects/{id}/media/{kind}` | `lang`, `line` for `mix` and `take` | `source`, `proxy`, `thumbnail`, `vocals`, `background`, `mix?lang=` or `take?lang=&line=` (only a line of this project, in one of its target languages), with range requests |
| `GET` | `/dub/projects/{id}/jobs`, `/dub/jobs/{job_id}` | none | Jobs with `status` (`queued`, `running`, `done`, `failed`, `cancelled`, `interrupted`), `stage`, `progress`, `message`, `error_code` |
| `POST` | `/dub/jobs/{job_id}/cancel`, `/dub/jobs/{job_id}/resume` | none | The job |

## Data directory

```
{data_dir}/
  voicebox.db             # SQLite database
  profiles/{id}/          # Voice samples per profile
  generations/            # Generated audio files
  cache/                  # Voice prompt cache (memory + disk)
  backends/               # Downloaded CUDA binary (if applicable)
```

Default location is the OS-specific app data directory. Override with `--data-dir` or the `VOICEBOX_DATA_DIR` environment variable.

## Code quality

Linting and formatting are enforced by [ruff](https://docs.astral.sh/ruff/), configured in `pyproject.toml`. See `STYLE_GUIDE.md` for conventions.

```bash
just check-python       # lint + format check
just fix-python         # auto-fix lint issues + reformat
just test               # run pytest
```

## Dependencies

Runtime dependencies are in `requirements.txt`. macOS-only MLX dependencies are in `requirements-mlx.txt`. Dev tools (ruff, pytest) are installed automatically by `just setup-python`.
