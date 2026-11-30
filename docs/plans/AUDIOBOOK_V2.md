# Audiobook Studio v2 — natural joins, human stutters, expressive temperature, chapter tuning

Builds on `AUDIOBOOK.md` (read it and its "Implementation notes" first). User feedback after listening to
the first full chapter (78 chunks, one cloned voice profile):

1. **Joins between chunks are too short.**
2. **Stutters sound robotic** ("ev... evaluate"): add a short, real pause before the corrected word.
3. **Voice must not be monotone**: before generation, automatically analyse the script and preset a
   per-chunk temperature; after generation, an **equalizer under the chapter timeline** (one bar per chunk)
   lets the user change temperatures manually and regenerate only the changed chunks.
4. (Ours, protects goal 3) Higher temperature risks wrong words, so **verify every chunk with Whisper** and
   retry chunks whose word error rate is too high.

Everything below must keep v1 behaviour/tests working (update tests where defaults intentionally change).
The live server must keep working on an existing database (new columns via migrations).

## A. Settings (AudiobookSettings) — changes and additions

| key | type / range | default | note |
|---|---|---|---|
| `sentence_gap_ms` | int 0-3000 | **550** (was 250) | chunk ends mid-paragraph |
| `paragraph_gap_ms` | int 0-4000 | **850** (was 450) | chunk ends at paragraph end |
| `heading_gap_ms` | int 0-5000 | **1300** (was 800) | next chunk starts a new section |
| `stutter_pause_ms` | int 0-1500 | **300** | silence inserted before the corrected word of a stutter; 0 = off |
| `auto_temperature` | bool | **true** | run the expressiveness pass at import/replan |
| `temperature_base` | float 0.3-1.5 | **0.9** | Qwen's own default |
| `expressiveness` | float 0-2 | **1.0** | scales every chunk's deviation from base (0 = flat base, 2 = double) |
| `temperature_min` / `temperature_max` | float 0.3-1.5 | **0.72 / 1.05** | clamp |
| `verify_with_whisper` | bool | **true** | transcribe each new chunk, compute WER vs its text |
| `max_wer` | float 0-1 | **0.15** | above → chunk rejected and retried (counts toward `max_retries`) |

Existing `temperature` (global override) keeps working: precedence is
`chunk.temperature` (if not null) → `settings.temperature` → model default.
Missing keys in stored project settings JSON fall back to these defaults (old projects keep loading).

## B. Pauses are computed at stitch time, not baked at plan time

- New chunk column `boundary`: `"sentence" | "paragraph" | "heading" | "end"` — what follows the chunk.
  Planner sets it (`ChunkPlan.boundary`, new field, keep `pause_after_ms` for back-compat computed from the
  options). Migration backfills existing rows: last chunk of chapter → `end`; next chunk `kind == "heading"` →
  `heading`; else `pause_after_ms >= old paragraph default (450)` → `paragraph`; else `sentence`.
- `stitch_chapter` derives each gap from `boundary` × CURRENT project settings, so changing gap sliders +
  "Restitch" re-times a finished chapter with no regeneration.
- Stitcher records each chunk's start time in the chapter file → new column `offset_seconds` (float),
  plus `pause_after_ms` is updated to the gap actually used.

## C. Human stutters (alignment-based pause)

- Stutter detection in a chunk's text (pure, in `script_text.py`):
  `find_stutters(text) -> list[Stutter(fragment, word, char_start)]` recognising the rendered forms of every
  stutter style: `frag... word`, `frag, word`, `frag-word` where `word.lower().startswith(frag.lower())`.
- New module `backend/services/audiobook_qa.py` (lazy singleton, thread-safe):
  `transcribe_words(audio: np.ndarray, sr: int) -> Transcript(text, words=[Word(text, start, end)])` using
  `transformers.pipeline("automatic-speech-recognition", model="openai/whisper-base", return_timestamps="word")`
  on CUDA fp16 when available, else CPU fp32; resample to 16 kHz; `chunk_length_s=30`.
  Model id configurable via env `VOICEBOX_AUDIOBOOK_WHISPER` (default `openai/whisper-base`).
  `unload()` frees it. Never imports torch at module import time (keep `import backend.services.audiobook` cheap).
- `stutter_cut_points(transcript, stutters, sr) -> (cuts: list[int sample offsets], warnings)`:
  for each stutter in order, find the next transcript word (after the previous match) whose normalised text
  (lowercase, letters only) equals `word` or has similarity ≥ 0.8 (difflib) — the *corrected* word.
  Reject the match (warning, no cut) if that token itself starts with the fragment AND is longer than `word`
  (Whisper glued fragment+word), or if no candidate within the next 6 tokens. Cut = `int((start - 0.02) * sr)`,
  clamped ≥ 0. Cuts stored on the chunk in `stutter_cuts` (JSON list of ints; `[]` = analysed, none;
  NULL = not analysed yet).
- Stitch inserts `stutter_pause_ms` of silence at each cut with 8 ms fade-out before / fade-in after.
  For chunks whose text has stutters but `stutter_cuts IS NULL` (generated before v2), stitch computes them
  lazily (Whisper on that chunk) and persists — so restitching the existing chapter gives it real pauses.

## D. Whisper verification (accuracy guard)

- After a chunk passes the existing validation, if `verify_with_whisper`: one `transcribe_words` call
  (shared with C), `wer = word_error_rate(chunk.text, transcript.text)` using a normaliser that expands
  digits/symbols with the sanitizer's own speller on BOTH sides (Whisper writes "256", "$40", "80%"), drops
  stutter fragments, lowercases, strips punctuation (see `scratchpad` reference implementation below).
  If `wer > max_wer` → reject (reason `"Whisper WER 23% > 15%"`) → retried with the next seed like any
  other rejection. Store `wer` and `transcript` (text) on the chunk; also store `stutter_cuts` from the same
  transcript.
- If Whisper fails to load (offline, missing), log once, skip verification (wer NULL), never fail the chunk.
- Reference normaliser that proved correct on that 78-chunk test chapter (overall WER 0.67%):
  ```python
  _opts = SanitizeOptions(stutter_style="drop", split_fused_headings=False)
  def norm(s):
      s = re.sub(r"\b(\w{1,6})\.\.\. (?=\1)", "", s, flags=re.I)
      s = sanitize_paragraphs([s], _opts).clean_text.lower().replace("...", " ")
      s = re.sub(r"[^a-z0-9' ]+", " ", s)
      return [w.strip("'") for w in s.split() if w.strip("'")]
  ```
  (word-level Levenshtein / len(ref)). Put `normalise_for_wer` + `word_error_rate` in `script_text.py`
  (pure, unit-tested).

## E. Expressiveness pass (auto temperature)

Pure function in `script_text.py`:
`plan_temperatures(texts: list[str], kinds: list[str], opts: TemperatureOptions) -> list[TemperatureChoice(value, note)]`
`TemperatureOptions(base=0.9, expressiveness=1.0, t_min=0.72, t_max=1.05)`.
Per chunk, a signed `delta` from features (document weights as module constants, tested):
- questions: +0.035 per `?` sentence, cap +0.07
- exclamations: +0.04 per `!`, cap +0.06
- rhetorical / emphatic cues (case-insensitive, word-boundary): "here's", "imagine", "remember", "important",
  "notice", "trap", "great work", "welcome", "well,", "no.", "now,", "so,", "alright", "let's" → +0.015 each, cap +0.05
- heading chunk (section opener): +0.02
- number density = number-words / words (one, two... hundred, thousand, point, percent, dollars...):
  ≥ 0.25 → −0.12; ≥ 0.15 → −0.07; ≥ 0.08 → −0.03 (calculations need stable delivery)
- enumerations ("First,", "Second,", "Third,", "Fourth,", "Fifth,", "Finally,") ≥ 2 in chunk → −0.02
- neighbour smoothing: final delta = 0.6·own + 0.2·prev + 0.2·next (avoid abrupt jumps between chunks)
- value = clamp(base + expressiveness·delta, t_min, t_max), rounded to 0.01
- `note` = short human explanation, e.g. `"questions +0.07, calc-heavy -0.07"` (or `"neutral"`)
Run at import / replan / text edit when `auto_temperature`; stored as `auto_temperature` and (unless locked)
`temperature`. When `auto_temperature` is false, `temperature` = NULL (settings/model default applies).
Changing `temperature_base/expressiveness/min/max/auto_temperature` re-runs the pass for ALL chapters'
unlocked chunks (including generated ones → they become "dirty", see F) — done chunks are NOT regenerated
automatically.

## F. Temperature tuning after generation (equalizer)

New chunk columns: `temperature` (float NULL), `auto_temperature` (float NULL), `temperature_locked` (bool,
default false — set when the user edits a bar), `temperature_note` (str NULL), `temperature_used` (float NULL:
effective temperature actually used for the stored take; NULL for pre-v2 takes = treat as 0.9),
`wer` (float NULL), `transcript` (text NULL), `stutter_cuts` (JSON text NULL), `offset_seconds` (float NULL),
`boundary` (str NULL). Add all via `migrations._add_column` helpers (idempotent), backfill `boundary`.

`is_dirty` (computed, API only) = `status == "done"` and `abs(effective_temperature - (temperature_used or 0.9)) > 0.005`.

### Endpoints (add to `routes/audiobook.py`)

| Method & path | Body | Returns |
|---|---|---|
| `PUT /audiobook/chapters/{id}/temperatures` | `{items: [{chunk_id, temperature: float \| null}]}` (null = unlock, back to auto) | `AudiobookChapterDetail` |
| `POST /audiobook/chapters/{id}/auto-temperature` | – | `AudiobookChapterDetail` (re-run pass for unlocked chunks) |
| `POST /audiobook/chapters/{id}/regenerate-dirty` | – | `AudiobookChapterDetail` (dirty chunks → `pending`, keep old wav until replaced; chapter → `queued`; job generates them then restitches; 409 if running) |

`POST /audiobook/chapters/{id}/restitch` already exists — now also applies new gaps + stutter pauses.

### Schema additions

`AudiobookChunk` += `boundary, temperature, auto_temperature, temperature_locked, temperature_note,
temperature_used, effective_temperature, is_dirty, wer, transcript, stutter_count, stutter_cuts_count,
offset_seconds`.
`AudiobookChapterSummary` += `dirty_count`, `avg_wer` (mean over chunks with wer).
`AudiobookSettings` += keys in section A.

## G. Generation uses per-chunk temperature

`_gen_kwargs` takes the chunk's effective temperature; batch groups split by temperature (or batch_size
forced to 1 when temperatures differ). After storing a take: `temperature_used = effective temperature`.

## H. Frontend

- `ProjectSettings`: new controls — stutter pause slider (0-1000 ms), auto-temperature switch,
  expressiveness slider (0-2, labels "Flat / Natural / Lively"), base temperature, min/max, Whisper verify
  switch + max WER slider; gap sliders show new defaults. Changing settings that only affect stitching shows
  a hint "Restitch finished chapters to apply".
- **ChapterPlayer** (replaces the plain `<audio>` on chapter rows and appears in an expandable "Tune" panel):
  - Audio element (hidden native controls replaced by play/pause, time, scrubbing).
  - **Timeline**: horizontal strip of chunk segments, widths ∝ (duration + gap) using `offset_seconds`
    (fallback: est seconds); playhead; click a segment → seek & select; hover → tooltip with chunk text,
    temperature, WER.
  - **Temperature equalizer** directly under the timeline, columns aligned to the segments: one vertical bar
    per chunk (height = temperature over [0.5, 1.2]), colour scale cool (low) → warm (high); drag vertically
    to set; drag across bars to "paint"; double-click resets to auto; locked bars show a small dot; dirty bars
    outlined; auto value shown as a faint tick. Keyboard: arrow keys adjust the selected bar by 0.01.
  - Toolbar: selected chunk (text, temperature numeric input, note, WER badge, play chunk, regenerate this
    chunk), "Reset all to auto", "Regenerate changed (N)" (calls `regenerate-dirty`), "Restitch".
  - Edits are batched & debounced (400 ms) into `PUT /temperatures`.
  - Works before generation too (presets visible/editable; widths from est seconds).
  - Must stay usable for 120 chunks at ~700 px (bars may be 4-6 px; selected bar enlarges in a zoom strip or
    the toolbar shows its value) and on narrow screens (horizontal scroll inside the component only).
- Chunk list (ChapterReview → Chunks tab): show temperature, WER badge, stutter-pause count, dirty marker.
- Types/client/hooks updated to match the schemas exactly; i18n keys in `en/translation.json`.

## I. Testing

- Pure: `find_stutters`, `normalise_for_wer`/`word_error_rate` (digits vs words → 0), `plan_temperatures`
  (feature weights, smoothing, clamp, expressiveness 0 → all base).
- Service (fake backend + fake QA module injected): per-chunk temperature reaches `gen_kwargs`; WER rejection
  retries; stutter cuts stored & silence inserted at stitch (length check); restitch with new gaps changes
  duration by the expected amount without regeneration; regenerate-dirty only regenerates dirty chunks;
  migration adds columns to an old-schema DB and backfills `boundary`.
- Frontend: `npx tsc --noEmit -p app`, biome on touched files, `cd web && npx vite build`.

## v2 implementation notes

### Files

Backend:
- `backend/utils/script_text.py`: `ChunkPlan.boundary`, `boundary_gap_ms`, `infer_boundary`, `find_stutters`
  (`Stutter` also has `word_start`), `normalise_for_wer` / `word_error_rate`, `TemperatureOptions`
  (`from_settings`), `TemperatureChoice`, `plan_temperatures` (weights are `TEMP_*` module constants). The CLI's
  chunk JSON includes `boundary`, `temperature`, `temperature_note`, and the CLI has `--temperature-base` /
  `--expressiveness` flags.
- `backend/services/audiobook_qa.py` (new): lazy, thread-safe Whisper pipeline (`VOICEBOX_AUDIOBOOK_WHISPER`,
  default `openai/whisper-base`). It runs CUDA fp16 when available, otherwise CPU fp32. Functions:
  `transcribe_words`, `parse_pipeline_output`, `stutter_cut_points`, `refine_cut`, `unload`, `is_loaded`.
  When the model cannot load it raises `WhisperUnavailableError`, logs once, and retries at most every 10 minutes.
- `backend/services/audiobook.py`: temperature pass, per-chunk `gen_kwargs` temperature, batches that never mix
  temperatures, Whisper WER check with retry, stitch-time gaps and stutter pauses, `offset_seconds`,
  `set_chunk_temperatures`, `apply_auto_temperatures`, `regenerate_dirty`. The QA module is injectable through
  the module attribute `audiobook.qa`.
- `backend/routes/audiobook.py`: `PUT /chapters/{id}/temperatures`, `POST /chapters/{id}/auto-temperature` and
  `POST /chapters/{id}/regenerate-dirty`.
- `backend/models.py`: settings keys, chunk and chapter-summary fields, `AudiobookTemperatureItem`,
  `AudiobookTemperaturesUpdate`.
- `backend/database/models.py`: the 10 new chunk columns.
- `backend/database/migrations.py`: `_migrate_audiobook_chunks` adds the columns and backfills `boundary`.
  `_backfill_audiobook_temperature_used` sets the take temperature on done chunks: the project's stored
  `temperature`, else 0.9. It runs only when the column is newly added.
- Tests: `backend/tests/test_script_text.py`, `test_audiobook_service.py` (an autouse fake QA, so no real
  Whisper), and `test_audiobook_v2.py` (new: tone backend + fake QA, endpoints, migration, upgrade paths).

Frontend (`app/src`):
- `lib/api/types.ts`, `lib/api/client.ts`, `lib/hooks/useAudiobook.ts` (debounced temperature editor,
  optimistic overlay that survives polls, auto/reset/regenerate-dirty mutations), `i18n/locales/en/translation.json`.
- `components/AudiobookTab/`:
  - New: `tuning.ts`, `Timeline.tsx`, `TemperatureEqualizer.tsx`, `TuneToolbar.tsx`, `ChapterPlayer.tsx`.
  - Changed: `ChapterRow.tsx`, `ChapterList.tsx`, `ChunkList.tsx`, `ChapterReview.tsx`, `ProjectView.tsx`,
    `ProjectSettings.tsx`.

### Deviations from the contract above

- The gap upper limits stay at the v1 values (sentence 5000, paragraph 5000, heading 10000 ms), so stored
  settings stay valid. The UI sliders stop at 2000 / 3000 / 4000 ms.
- Settings JSON stored by v1 holds exactly the v1 gap defaults (250 / 450 / 800) and no v2 key, because v1
  saved every default into the project. Such settings load with the v2 defaults. Gaps the user actually
  changed are kept.
- Gap changes no longer replan chapters, because gaps are not in `PLAN_SETTING_KEYS`. `pause_after_ms` in
  responses is the gap actually stitched when the chunk has an `offset_seconds`. Otherwise it is boundary ×
  current settings.
- When every retry fails the WER check, the lowest-WER take is kept. The chunk is `done` with
  `error = "Kept best of N take(s): Whisper WER x% > y%"`, and the chapter does not fail. Other rejection
  reasons still fail the chunk.
- `wer` stays null for `zh` / `ja`, because whitespace word splitting does not work for those scripts.
- `normalise_for_wer` also drops any short word (up to 6 letters) that the next word starts with, on both
  sides, which absorbs Whisper's own fragment spellings. It uses `\w`, so non-Latin letters survive.
  `find_stutters` skips comma forms whose fragment is a common real word ("No, not") and the sanitizer's real
  hyphen compounds ("re-read").
- `stutter_cut_points(..., text=, audio=)`:
  - Script/transcript alignment picks where each search starts.
  - Each cut snaps to the quietest 5 ms frame within -80 / +30 ms of Whisper's estimate.
  - Overlapping cuts are dropped.
  - A token equal to the fragment, or a strict prefix of the word, is never taken as the corrected word.
- `stutter_cuts_count` is null until the take has been analysed. It is 0 for done chunks whose text has no
  stutters. `effective_temperature` is always a number (0.9 when nothing is set).
- A pre-v2 take (`temperature_used` NULL) counts as generated at the project temperature when one is set,
  else at 0.9. The migration also writes that value into `temperature_used` for done chunks, so later changes
  to the project temperature do not mark old takes dirty. The frontend's optimistic dirty check uses the same
  rule.
- Chapters imported before v2 get their presets when they are next started, and when the chapter detail is
  viewed while the chapter is not generating. Only unlocked chunks that are not done are written, so finished
  takes never become dirty this way.
- `POST auto-temperature` follows `auto_temperature`: when it is off, unlocked chunks are set to null. `PUT
  temperatures` with null unlocks the chunk and re-runs the pass for it. Editing one chunk's text re-presets only
  that chunk.
- `regenerate-dirty`:
  - With nothing dirty, it returns 200 and leaves the chapter unchanged.
  - With no voice profile, it returns 400.
  - Dirty chunks keep their seed.
  - The toolbar's "Regenerate chunk" also keeps the seed for a dirty chunk.
- "Reset all to auto" in the UI runs `PUT /temperatures` (null for every locked chunk) and then
  `POST /auto-temperature`.
- Equalizer keys: Up/Down change the value by ±0.01 (±0.05 with Shift or PageUp/PageDown). Left/Right/Home/End
  move the selection. Delete/Backspace resets the bar to auto. Pressing the timeline snaps to the start of the
  chunk; dragging scrubs.
- Chapters that are not generated get widths estimated as words / 2.6 s + gap. Chapters stitched before v2
  (no `offset_seconds`) are scaled to the real chapter duration and shown as approximate (`~`).
- Whisper is unloaded at the end of every chapter or chunk job, and after a restitch when no job is running.
  It is never unloaded while another job is using it.

### Integration check (done)

- The API contract was checked by parsing `types.ts` and comparing it with real responses. Every required
  TypeScript field is present, every null is allowed, and responses have no extra keys. Endpoint paths, methods
  and bodies in `client.ts` match `routes/audiobook.py`.
- Upgrade path: a database was built with the v1 snapshot code (v1 schema, v1 import, v1-stitched chapter), then
  the v2 app was started on it. The migration added all 10 columns and backfilled `boundary` (sentence /
  paragraph / end) and `temperature_used`. The v1 gap defaults were upgraded to 550 / 850 / 1300, and v1 takes
  were not dirty.
- The new endpoints were then exercised with the real task queue, using a fake TTS backend and a fake QA:
  - The first restitch placed the lazy stutter pause and recorded the offsets. Its duration matched takes + gaps
    + pauses to 0.02 s.
  - Changing the gaps and restitching changed the duration by exactly the expected amount, with no regeneration.
  - `PUT temperatures` marked the chunk dirty. `regenerate-dirty` regenerated only that chunk, with its seed and
    `temperature=1.0` in `gen_kwargs`, then restitched. A second call while it was queued returned 409.
  - Unlock restored the auto preset. A pre-v2 pending chapter generated at its preset temperatures. A fresh
    import through `/audiobook/import` got boundaries and presets. Turning `auto_temperature` off cleared the
    presets, and `temperature_min > temperature_max` returned 400.

### Known limitations

- With auto temperature on, neighbouring chunks rarely share a temperature, so `batch_size` > 1 mostly runs one
  chunk at a time.
- Whisper verification costs about 150 MB of VRAM next to Qwen, about 0.3–0.5 s per chunk, and a few seconds of
  load time per job. The first restitch of a pre-v2 chapter transcribes its stutter chunks once.
- Whisper-base word timestamps are approximate. Refining helps, but a misaligned word can still shift a pause
  slightly. Glued or unmatched stutters get no pause; these are logged at debug level.
- Stored stutter cuts are sample offsets in the stored chunk wav. A wav replaced outside the normal store path
  leaves stale cuts.
- On calculation-heavy scripts, "calc-heavy" triggers often: the word "one" used as a pronoun counts as a number
  word.
- Temperature colours use CSS `color-mix(in oklab, …)`, which needs WebView2 / Chromium 111+ or Safari 16.2+.
  Scrollbars are hidden app-wide, so the equalizer's horizontal scroll on narrow screens is not visible.
- On touch devices, the first tap on a chapter's player placeholder mounts the real player, so playback can
  need a second tap.
- A running server must be restarted to run the migration and load the v2 code.
