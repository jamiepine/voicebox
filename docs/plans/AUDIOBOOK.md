# Audiobook Studio — long-form chapter generation from script zips

Status: implementation spec (contract shared by backend text, engine, service and frontend work).

## Goals

1. Generate long audio (25-40 min lecture chapters, 4-6k words) in one cloned profile, quickly, with
   consistent identity, natural prosody and no garbled tokens.
2. Drag-drop a `.zip` of chapter folders (each containing one `.docx` voiceover script) into a new
   **Audiobook** section; the app extracts, sanitizes, plans chunks on sentence boundaries, generates
   chapter-by-chapter (resumable), and stitches one mastered audio file per chapter.

Reference input: a 12-chapter script zip → `<root>/<Chapter Folder>/<one .docx>` × 12. Folder names contain
`& , ; '` and usually end in ` Expand`. No numeric prefixes. One sentence per paragraph (median 66
chars, max ~310). Headings fused into the next sentence ("Learning Curves What You Will Learn. Before
we begin..."). Only special characters present: `-` (compounds, spelled-out numbers, ~60 deliberate
stutters like `ev-evaluate`, `con-consider`, `Ima-Imagine`), `:` and `;`.

## Module map

| Area | Files |
|---|---|
| Text (pure, no torch) | `backend/utils/script_text.py`, `backend/tests/test_script_text.py` |
| Engine | `backend/backends/pytorch_backend.py`, `backend/utils/cache.py`, `backend/tests/test_qwen_gen_kwargs.py` |
| Service / API / DB | `backend/database/models.py`, `backend/database/__init__.py`, `backend/database/migrations.py` (path normalisation only), `backend/config.py`, `backend/models.py`, `backend/services/audiobook.py`, `backend/routes/audiobook.py`, `backend/routes/__init__.py`, `backend/app.py` (startup sweep), `backend/tests/test_audiobook_service.py` |
| Frontend | `app/src/router.tsx`, `app/src/components/Sidebar.tsx`, `app/src/components/AudiobookTab/**`, `app/src/lib/api/client.ts`, `app/src/lib/api/types.ts`, `app/src/lib/hooks/useAudiobook.ts`, `app/src/i18n/locales/en/translation.json`, `tauri/src-tauri/tauri.conf.json` (`dragDropEnabled: false`) |

## 1. Text module contract — `backend/utils/script_text.py`

Stdlib only (`zipfile`, `xml.etree.ElementTree`, `re`, `unicodedata`, `dataclasses`). `inflect` optional
(import lazily; fall back to a small built-in number speller for 0-999,999,999 and decimals).

```python
@dataclass
class ChapterSource:
    key: str               # stable: relative folder path inside zip (after wrapper strip), or docx stem
    title: str             # folder name with trailing " Expand" removed, whitespace-normalised
    folder: str            # relative folder path inside zip
    docx_names: list[str]  # entries used (normally 1); concatenated in natural-sort order if >1
    paragraphs: list[str]  # raw paragraph text, empty ones dropped
    warnings: list[str]

def docx_paragraphs(data: bytes) -> list[str]
    # word/document.xml; iterate body w:p (incl. inside tables) in order; join w:t; w:tab/w:br -> " ";
    # skip w:delText / w:instrText; html-unescape is implicit in XML parsing.
def read_script_zip(path_or_bytes) -> tuple[list[ChapterSource], list[str]]
    # never extract to disk (zip-slip safe); skip __MACOSX/, ~$*, .DS_Store, non-.docx;
    # group by the docx's IMMEDIATE parent folder; strip one common wrapper prefix if all entries
    # share it; a docx at zip root becomes its own chapter (title = stem); natural sort by folder;
    # caps: <= 500 entries, <= 200 MB uncompressed total, <= 20 MB per docx (raise ValueError).

@dataclass
class Change:
    rule: str; before: str; after: str; paragraph: int

@dataclass
class SanitizeOptions:
    stutter_style: Literal["drop", "comma", "ellipsis", "keep"] = "drop"
        # drop: "ev-evaluate" -> "evaluate"; comma: "ev, evaluate"; ellipsis: "ev... evaluate";
        # keep: leave hyphen (NOT recommended)
    expand_numbers: bool = True       # digits, %, $, & , +, =, / between words, ordinals, decimals, years
    expand_abbreviations: bool = True # e.g. i.e. vs. etc. Mr. Dr. ...
    split_fused_headings: bool = True
    lexicon: dict[str, str] = {}      # whole-word, case-sensitive replacements applied first ("CMA": "C M A")

@dataclass
class Sentence:
    text: str
    is_heading: bool

@dataclass
class SanitizedParagraph:
    sentences: list[Sentence]

@dataclass
class SanitizeResult:
    paragraphs: list[SanitizedParagraph]
    clean_text: str            # paragraphs joined by "\n\n", sentences by " " (what the user edits)
    changes: list[Change]      # capped at 2000 entries
    warnings: list[str]
    removed_chars: dict[str, int]

def sanitize_paragraphs(paragraphs: list[str], opts: SanitizeOptions) -> SanitizeResult
def parse_clean_text(clean_text: str) -> list[SanitizedParagraph]
    # inverse used after the user edits clean_text: split on blank lines into paragraphs, then sentences;
    # heading detection re-run (a sentence on its own line ending without terminal punctuation, or the
    # Title-Case heuristic, is a heading)
```

Sanitizer rule order (each logs `Change`s):
1. NFKC; remove zero-width chars, soft hyphen (U+00AD), BOM; normalise all whitespace to single spaces.
2. Lexicon replacements.
3. Strip markup: `*`, `#`, `_` emphasis, `[...]`/`{...}` stage directions removed entirely,
   `(...)` → `, ... ,` (keep content), bullets (`•·▪►‣◦-*` at paragraph start), leading numbering `1.`/`1)`.
4. Quotes: curly → straight; drop `"` entirely; keep apostrophes only inside/at end of words
   (`it's`, `students'`).
5. Dashes: em/en dash, ` - `, `--`, `―` between words → `, `; `\d+\s*[-–]\s*\d+` → `N to M`.
6. **Stutters** (must run before compound rule): `\b([A-Za-z]{1,6})-([A-Za-z]{2,})\b` where
   `second.lower().startswith(first.lower())` and `len(first) < len(second)` → per `stutter_style`.
   Also repeated-word stutters "Let's, let's" / "Now, now" are left untouched (natural, pronounceable).
7. Compound hyphens between letters/digits → space (`cost-of-goods-sold` → `cost of goods sold`,
   `Eighty-Two-Thousand` → `Eighty Two Thousand`). Prefix hyphens like `re-evaluate`, `co-op`,
   `e-commerce` → `re evaluate` etc. (the stutter rule already excluded stutters).
8. Symbols & numbers (if `expand_numbers`): `%`→` percent`, `$12.5`→`twelve point five dollars`,
   `&`→` and `, `+`→` plus `, `=`→` equals `, `/` between words → ` or `, `@` → ` at `,
   digits → words (ordinals `1st`, decimals, comma-grouped thousands, years 1900-2099 read as years).
9. Abbreviations (if enabled): `e.g.`→`for example`, `i.e.`→`that is`, `vs.`→`versus`, `etc.`→`et cetera`,
   `Mr.`/`Mrs.`/`Dr.`/`St.` → full words. URLs/emails removed with a warning.
10. Ellipses `…` → `...`; collapse `!!`/`??`/`?!`; `;` → `,`? **No**: keep `;` and `:` (they are
    pronounceable pauses for Qwen). Remove spaces before punctuation; ensure space after.
11. **Fused headings** (if `split_fused_headings`): within each paragraph, split into sentences with
    `(?<=[.!?])\s+(?=[A-Z])` (guarding abbreviations/decimals). The FIRST sentence of a paragraph is a
    heading if: 2-14 words, ≥ 60% of words (ignoring small words: a an and as at but by for in of on or
    the to vs with is are not do does) start uppercase, no comma, ends with `.`, and it is NOT the only
    sentence starting with a pronoun/adverb (`We`, `Let's`, `Now`, `So`, `This`, `It`, `Here`...).
    The very first paragraph's first sentence of a chapter is always a heading (title).
12. Every paragraph ends with terminal punctuation (append `.`).
13. Final whitelist: `[A-Za-z0-9 .,;:!?'\-]` plus non-Latin letters (keep `\p{L}` via `str.isalpha()`);
    everything else removed and counted in `removed_chars`. Collapse spaces / duplicate punctuation.

```python
@dataclass
class ChunkPlan:
    index: int
    text: str
    chars: int
    words: int
    kind: Literal["heading", "body"]   # "heading" if the chunk starts with a heading sentence
    pause_after_ms: int
    max_new_tokens: int
    est_seconds: float

@dataclass
class PlanOptions:
    target_chars: int = 400
    min_chars: int = 150
    max_chars: int = 600
    sentence_gap_ms: int = 250   # chunk ended mid-paragraph
    paragraph_gap_ms: int = 450  # chunk ended at a paragraph end
    heading_gap_ms: int = 800    # pause after a heading-only chunk / before a new section
    words_per_second: float = 2.6

def plan_chunks(paragraphs: list[SanitizedParagraph], opts: PlanOptions) -> list[ChunkPlan]
```

Planner rules:
- Never split inside a sentence unless one sentence > `max_chars`; then split at the last `;:,` before
  `max_chars`, then last space.
- A heading sentence always STARTS a new chunk (sections never share a chunk). The heading stays in the
  same chunk as the following body sentences (so prosody flows "Heading. First sentence...").
  The previous chunk's `pause_after_ms` becomes `heading_gap_ms`.
- Within a section, pack whole sentences with **balanced** sizes: `n = ceil(section_chars / target)`,
  then greedily fill each chunk toward `section_chars / n`, preferring to break at paragraph ends when
  within ±35% of the ideal size; never exceed `max_chars`; merge a trailing chunk < `min_chars` into its
  predecessor if the result ≤ `max_chars`.
- `pause_after_ms`: `paragraph_gap_ms` if the chunk ends at a paragraph end, else `sentence_gap_ms`;
  last chunk of chapter = 0.
- `max_new_tokens = ceil(words / words_per_second * 12 * 1.6) + 48` (12 Hz codec, 60% headroom), clamp
  [96, 4096]. `est_seconds = words / words_per_second`.

## 2. Engine contract — `backend/backends/pytorch_backend.py`

- `PyTorchTTSBackend.supports_gen_kwargs = True` (class attribute).
- `async def generate(self, text, voice_prompt, language="en", seed=None, instruct=None, gen_kwargs: dict | None = None)`
  forwards whitelisted keys `max_new_tokens, temperature, top_p, top_k, repetition_penalty,
  subtalker_temperature, subtalker_top_p, subtalker_top_k, do_sample` (drop `None`s) to
  `model.generate_voice_clone(...)`. Verify the upstream `qwen_tts` API (github.com/QwenLM/Qwen3-TTS,
  `qwen_tts/inference/qwen3_tts_model.py`) accepts them as kwargs.
- `async def generate_batch(self, texts: list[str], voice_prompt, language="en", seed=None, gen_kwargs=None) -> list[tuple[np.ndarray, int]]`
  — one batched `generate_voice_clone(text=[...], voice_clone_prompt=<prompt repeated per item>, language=[...])`
  call if upstream supports list inputs; otherwise sequential fallback. `supports_batch = True` only when
  the list path is real. `max_new_tokens` for a batch = max of items.
- Voice-prompt cache fix: memory hit must accept the `list[VoiceClonePromptItem]` that
  `create_voice_clone_prompt` returns; disk cache stores a dict of tensors/primitives (no pickled
  dataclass) and rebuilds the items; cache key prefixed with model size + device so CPU/GPU and 0.6B/1.7B
  never collide. Keep `utils/cache.py` API backward compatible.
- On CUDA: `torch.backends.cuda.matmul.allow_tf32 = True`, `torch.backends.cudnn.allow_tf32 = True`,
  `torch.backends.cudnn.benchmark = True`; load in `bfloat16` when supported; `attn_implementation="sdpa"`
  if the loader accepts it (keep current behaviour otherwise). Wrap inference in `torch.inference_mode()`.
- Other backends untouched. Callers detect capabilities with `getattr(backend, "supports_gen_kwargs", False)`
  and `getattr(backend, "supports_batch", False)`.

## 3. Service / API / DB contract

### Tables (`backend/database/models.py`, created by `create_all`)

`audiobook_projects`: id (uuid str pk), name, profile_id, ref_sample_id (nullable; null = profile
default/all samples), engine (default "qwen"), model_size (default "1.7B"), language (default "en"),
seed (int, default random 0..2^31 at import), settings (JSON text), source_filename, status
(`draft|queued|running|paused|completed|failed`), created_at, updated_at.

`audiobook_chapters`: id, project_id (index), chapter_index (int), include (bool), title, source_key,
raw_text (paragraphs joined by "\n\n"), clean_text, changes (JSON), warnings (JSON), words, chunks_total,
chunks_done, status (`pending|queued|running|paused|interrupted|completed|failed`), output_path, duration,
error, started_at, finished_at, gen_seconds (float, wall time spent generating).

`audiobook_chunks`: id, chapter_id (index), chunk_index, text, kind, pause_after_ms, max_new_tokens,
seed, status (`pending|done|failed`), attempts, audio_path, duration, error.

Storage: `config.get_audiobooks_dir()` → `<data>/audiobooks/<project_id>/<NN>-<slug>/chunk_0001.wav`
and `<data>/audiobooks/<project_id>/<NN>-<slug>.wav` (+ `.mp3` when requested and ffmpeg is present).
Store via `config.to_storage_path`; add the path columns to `migrations._normalize_storage_paths`.

### Settings JSON (defaults)

```json
{ "target_chars": 400, "min_chars": 150, "max_chars": 600,
  "sentence_gap_ms": 250, "paragraph_gap_ms": 450, "heading_gap_ms": 800,
  "stutter_style": "ellipsis", "expand_numbers": true, "expand_abbreviations": true,
  "split_fused_headings": true, "lexicon": {},
  "temperature": null, "top_p": null, "top_k": null, "repetition_penalty": null,
  "batch_size": 1, "max_retries": 2, "validate_duration": true,
  "target_lufs": -18.0, "apply_profile_effects": true, "output_format": "wav" }
```
`output_format`: `wav | mp3 | both`. `batch_size` 1-4 (only used when backend `supports_batch`).

### Endpoints (`backend/routes/audiobook.py`, prefix `/audiobook`, tag `audiobook`)

| Method & path | Body | Returns |
|---|---|---|
| `POST /audiobook/import` | multipart `file` (.zip ≤ 200 MB), optional form `profile_id`, `name` | `AudiobookProjectDetail` |
| `GET /audiobook/projects` | – | `AudiobookProjectSummary[]` |
| `GET /audiobook/projects/{id}` | – | `AudiobookProjectDetail` |
| `PATCH /audiobook/projects/{id}` | `AudiobookProjectUpdate` | `AudiobookProjectDetail` (re-sanitizes + replans all not-started chapters if text/plan settings changed) |
| `POST /audiobook/projects/{id}/reorder` | `{chapter_ids: string[]}` | `AudiobookProjectDetail` |
| `DELETE /audiobook/projects/{id}` | – | `{ok: true}` (cancels jobs, deletes files) |
| `POST /audiobook/projects/{id}/start` | `{chapter_ids?: string[]}` (default: all included, not completed) | `AudiobookProjectDetail` |
| `POST /audiobook/projects/{id}/cancel` | – | `AudiobookProjectDetail` (running → paused, queued → pending) |
| `GET /audiobook/projects/{id}/export` | – | zip of finished chapter audio (`NN - Title.wav/.mp3`) |
| `GET /audiobook/chapters/{id}` | – | `AudiobookChapterDetail` (incl. raw_text, clean_text, changes, chunks) |
| `PATCH /audiobook/chapters/{id}` | `{title?, include?}` | `AudiobookChapterDetail` |
| `PUT /audiobook/chapters/{id}/text` | `{clean_text}` | `AudiobookChapterDetail` (replan; resets chunks/output; 409 if running) |
| `POST /audiobook/chapters/{id}/start` | – | `AudiobookChapterDetail` (enqueue/resume one chapter) |
| `POST /audiobook/chapters/{id}/restitch` | – | `AudiobookChapterDetail` |
| `GET /audiobook/chapters/{id}/audio` | – | FileResponse (wav; `?format=mp3` if exists) |
| `POST /audiobook/chunks/{id}/regenerate` | `{text?, seed?}` | `AudiobookChunk` (regenerates synchronously through the queue, then restitches if chapter completed) |
| `GET /audiobook/chunks/{id}/audio` | – | FileResponse |

Schemas (`backend/models.py`):
```
AudiobookSettings            (all keys above, with defaults + validation ranges)
AudiobookProjectUpdate       {name?, profile_id?, ref_sample_id? (""=clear), engine?, model_size?, language?, seed?, settings?: partial dict}
AudiobookChunk               {id, chunk_index, text, kind, pause_after_ms, seed, status, attempts, duration?, error?, has_audio}
AudiobookChapterSummary      {id, chapter_index, include, title, words, chunks_total, chunks_done, status, duration?, error?,
                              has_audio, warnings_count, changes_count, est_seconds, gen_seconds?, eta_seconds?}
AudiobookChapterDetail       AudiobookChapterSummary + {raw_text, clean_text, changes: [{rule,before,after,paragraph}], warnings: [str], chunks: AudiobookChunk[]}
AudiobookProjectSummary      {id, name, profile_id, profile_name?, status, chapters_total, chapters_done, created_at, updated_at}
AudiobookProjectDetail       AudiobookProjectSummary + {ref_sample_id?, engine, model_size, language, seed, settings: AudiobookSettings,
                              source_filename?, chapters: AudiobookChapterSummary[], current_chapter_id?, current_chunk_index?,
                              realtime_factor? (audio seconds / gen seconds, measured), import_warnings: [str]}
```

### Job execution (`backend/services/audiobook.py`)

- `import_zip(upload_path, filename, profile_id?, name?)`: `read_script_zip` → per chapter
  `sanitize_paragraphs` + `plan_chunks` → persist project (status `draft`), chapters (`pending`), chunks
  (`pending`). Default profile: given id, else none (UI must pick before start; start → 400 if missing).
- `start(project_id, chapter_ids?)`: mark chapters `queued`, enqueue **one queue job per chapter** with
  `task_queue.enqueue_generation(f"audiobook:{chapter_id}", run_chapter(chapter_id))` so ordinary
  generations interleave between chapters. Model loaded once per chapter (stays loaded between).
- `run_chapter`: status `running`; resolve backend via `get_tts_backend_for_engine(engine)`,
  `load_engine_model`; build voice prompt ONCE (if `ref_sample_id`: `backend.create_voice_prompt(sample
  path, sample reference_text)`; else `profiles.create_voice_prompt_for_profile`). For each `pending`
  chunk (in order; batches of `batch_size` when supported): check cancel flag → generate with
  `seed = project.seed + chunk_index` (retry `+1000*attempt`), `gen_kwargs` (sampling settings +
  per-chunk `max_new_tokens`) → validate (`has_tts_runaway` if available; duration in
  `[0.35, 2.6] × est_seconds` when `validate_duration`) → `trim_tts_output(..., max_internal_silence_ms=None)`
  edge trim → save chunk wav (24 kHz mono float→16-bit) → commit chunk `done`, `chunks_done`,
  `gen_seconds`. Run blocking torch work with `asyncio.to_thread` (follow existing backends).
  On chunk failure after `max_retries`: chunk `failed`, chapter `failed` with error, stop chapter.
  `asyncio.CancelledError` / cancel flag → chapter `paused` (chunks done are kept); resume skips done chunks.
- `stitch_chapter(chapter_id)`: preallocated float32 buffer; per chunk: 8 ms fade-in, 12 ms fade-out,
  RMS-match each chunk to the chapter median (clamp gain to ±6 dB), then `pause_after_ms` of silence;
  apply profile `effects_chain` once if `apply_profile_effects`; loudness-normalise to `target_lufs` with
  `pyloudnorm` (fallback RMS) followed by a soft limiter (tanh knee at -1 dBFS, no hard clip); write wav
  (+ mp3 via `utils/ffmpeg` if `output_format` asks and ffmpeg exists); set chapter `completed`,
  `duration`, `output_path`. Project becomes `completed` when all included chapters are.
- Startup sweep (`app.py` lifespan, after DB init): chapters `running|queued` → `interrupted`;
  projects `running|queued` → `paused`.
- Progress: `GET /audiobook/projects/{id}` is cheap (no chunk texts) and polled by the UI every 1.5 s
  while anything runs. `eta_seconds` = remaining est audio seconds / measured realtime factor.
- No `Generation` rows per chunk (avoids History spam / autoplay).

## 4. Frontend contract

- New route `/audiobook`, sidebar entry (lucide `BookAudio` icon, `nav.audiobook` = "Audiobook"),
  between Stories and the next tab.
- `components/AudiobookTab/`:
  - `AudiobookTab.tsx` — left: project list + "New from zip" drop target; right: selected project.
  - `ZipDropZone.tsx` — full-area HTML5 drag-and-drop (dragDepth counter) + click-to-browse hidden
    `<input type="file" accept=".zip">`; shows upload progress; on success selects the new project.
  - `ProjectHeader.tsx` — name, profile select (existing profiles list hook), reference-sample select
    (profile samples, "All samples (default)"), engine/model display (Qwen 1.7B default), Start / Pause /
    Export buttons, overall progress + ETA + measured speed ("1.3× realtime").
  - `ProjectSettings.tsx` — collapsible: chunk target/min/max sliders, gap sliders, stutter style select,
    expand numbers/abbreviations toggles, heading split toggle, lexicon editor (key → spoken), sampling
    (temperature/top_p/top_k/repetition penalty, blank = model default), batch size, max retries,
    target LUFS, output format, seed. Saves via PATCH (debounced).
  - `ChapterList.tsx` — ordered rows (drag to reorder via existing dnd-kit if present, else up/down
    buttons), include checkbox, title, words, est. duration, chunks done/total progress bar, status badge,
    warnings/changes counts, play (`<audio preload="none">`) + download when completed, start/resume per chapter.
  - `ChapterReview.tsx` — dialog/drawer: tabs "Clean script" (editable textarea → PUT text),
    "Changes" (rule, before → after list), "Original", "Chunks" (each chunk: text, status, play, regenerate
    with optional edited text / new seed).
- API: add methods to `app/src/lib/api/client.ts` (multipart via `FormData` + `fetch`, same base URL /
  headers logic as existing upload methods), types in `types.ts`, react-query hooks in
  `lib/hooks/useAudiobook.ts` (poll 1500 ms while project status is queued/running).
- i18n: add keys to `en/translation.json` only (other locales fall back to en).
- `tauri.conf.json`: `"dragDropEnabled": false` on the main window so HTML5 file drops reach the webview
  on Windows (no existing feature uses Tauri's native drag-drop event).

## Implementation notes

### Files changed

| Area | Files |
|---|---|
| Text | `backend/utils/script_text.py` (new), `backend/tests/test_script_text.py` (new) |
| Engine | `backend/backends/pytorch_backend.py`, `backend/utils/cache.py`, `backend/tests/test_qwen_gen_kwargs.py` (new) |
| Service / API / DB | `backend/database/models.py`, `backend/database/__init__.py`, `backend/database/migrations.py`, `backend/config.py`, `backend/models.py`, `backend/services/audiobook.py` (new), `backend/routes/audiobook.py` (new), `backend/routes/__init__.py`, `backend/app.py`, `backend/tests/test_audiobook_service.py` (new) |
| Frontend | `app/src/router.tsx`, `app/src/components/Sidebar.tsx`, `app/src/lib/api/client.ts`, `app/src/lib/api/types.ts`, `app/src/lib/hooks/useAudiobook.ts` (new), `app/src/i18n/locales/en/translation.json`, `app/src/components/AudiobookTab/*` (new: AudiobookTab, ZipDropZone, ProjectList, ProjectView, ProjectHeader, ProjectSettings, SettingsFields, LexiconEditor, ChapterList, ChapterRow, ChapterReview, ChunkList, StatusBadge, format.ts), `tauri/src-tauri/tauri.conf.json` |

### Deviations from the contract

Text (`script_text.py`)
- Rule order differs in three places (same output contract): URL/email removal runs right after the
  lexicon; the whitelist runs per paragraph before sentence splitting; terminal punctuation is added
  before heading detection. Extra rule `paragraph_join`: a paragraph with no terminal punctuation
  followed by one starting lowercase is joined.
- Headings: must not be a paragraph's only sentence (except the chapter's first sentence), must not start
  with a pronoun/adverb (We, Let's, Now, So, This, It, Here, First, Next...), may end in `?`; runs of
  number words / spelled letters count as one word for the 2-14 limit; stutter fragments are ignored.
- Stutters: lookahead-based, repeats up to 3 (`e-e-evaluate`), exception list for real compounds
  (`re-read`, `co-counsel`, `one-on-one`, `no-nonsense`, `T-test`, `S-shaped`...). `drop` only capitalises
  the kept word at sentence start.
- Numbers below 10^15 always use the built-in speller ("one hundred and five"); `inflect` only above.
  Extras: year ranges (`2023/24`), ratios (`3:1` -> "three to one"), `$40/hour` -> "per".
- `read_script_zip` strips a shared wrapper folder only when some script is >= 3 levels deep, so a lone
  `Chapter A/x.docx` keeps its folder title. Raises `ValueError` for every unusable upload.
- Additions: `ChapterSource.warnings` defaults to `[]`; `SanitizeOptions.from_settings` /
  `PlanOptions.from_settings`; `parse_clean_text(clean_text, *, detect_headings=True)`;
  `number_to_words`, `max_new_tokens_for_words`; CLI `python -m backend.utils.script_text <zip>`.
- Planner never leaves a heading alone in a chunk if the next sentence fits; an over-long sentence is
  split at the last `;:,` only when that keeps >= max_chars/3, else at the last space, else hard-cut.

Engine (`pytorch_backend.py`)
- Extra whitelisted key `subtalker_dosample` (upstream name). `generate_batch` also accepts one gen_kwargs
  dict per item (sampling from the first, `max_new_tokens` = max). The batch call does not pass `instruct`.
- `cudnn.benchmark` is skipped on ROCm and can be disabled with `VOICEBOX_CUDNN_BENCHMARK=0`; TF32 flags
  always set on CUDA. Non-CPU devices already loaded bfloat16; no `is_bf16_supported()` probe added.
- SDPA load falls back to the default loader only for attention-related `TypeError`/`ValueError`.
- Voice-prompt cache key: `qwen_{model_size}_{device}_<md5>`; disk format
  `{format_version: 1, items: [...]}` loaded with `weights_only=True`. `cache_voice_prompt` gained optional
  `disk_payload` / `write_disk`.

Service / API / DB
- Extra column `audiobook_projects.import_warnings` (JSON list). `audiobook_chunks.seed` is NULL by default
  meaning `project.seed + chunk_index`; responses always show the effective seed.
- `chapters_total` / `chapters_done` count included chapters only.
- Cancel never cancels a running chapter's asyncio task: it flags the chapter (`paused`), the chunk in
  flight finishes and is saved, then the job exits. Queued chapters are unqueued (`paused` if they have
  finished chunks, else `pending`). Restarting a paused chapter whose job is still finishing reuses that job.
- Regenerate runs on the queue as `audiobook-chunk:{chunk_id}`; the request waits up to 900 s, then
  returns the chunk with `status: "pending"` while the job continues. Without `seed` a random seed is drawn
  and stored. Deleting the project releases a waiting regenerate request (404).
- Changing profile / sample / engine / model size / language drops partially generated chapters' audio
  (completed chapters keep theirs) and returns 409 while chapters are generating. Text-setting changes
  re-sanitize not-started chapters from `raw_text` (manual clean-text edits on those are lost); plan-only
  changes replan from `clean_text`.
- Chunk files are 1-based (`chunk_0001.wav`); a chapter folder name is fixed once audio exists.
  `trim_tts_output` uses `min_silence_ms=80`; duration check upper bound is `2.6 x est + 1 s`.
- Settings ranges: target 50-2000, min 0-2000, max 100-5000 (min <= target <= max), gaps <= 5000/5000/10000,
  temperature 0.05-2, top_p (0,1], top_k 1-1000, repetition_penalty 1-2, retries 0-5, LUFS -40..-6,
  lexicon <= 1000 entries. Invalid settings on PATCH -> 400.

Frontend
- Zip import uses `XMLHttpRequest` (same FormData/base URL) for upload progress; audio URLs carry an
  optional `?v=` cache-buster. Engine/model is display-only ("Qwen 1.7B"); no selector.
- Only cloned profiles are offered (all profiles if none are cloned). Profile change PATCHes
  `{profile_id, ref_sample_id: ""}`. Regenerate is disabled while the chapter is queued/running.
- Book export on Tauri streams to disk via plugin-dialog `save()` + plugin-fs `writeFile(ReadableStream)`;
  web uses a Blob.

### Performance (measured, RTX 5060 8 GB, Qwen3-TTS 1.7B Base, bf16, ICL prompt from a 27 s reference)

| Path | Speed (audio s / wall s) | Peak VRAM |
|---|---|---|
| Installed v0.5.0, CPU (i9-14900K) | ~0.06x | – |
| Stock `qwen_tts`, batch 1 | 0.60x | 4.2 GB |
| Stock `qwen_tts`, batch 2 | 1.14x | 5.7 GB |
| Stock `qwen_tts`, batch 4 | 0.39x (VRAM spill) | 7.2 GB |
| `faster-qwen3-tts` 0.3.2 CUDA graphs, batch 1 | 2.25x | 5.3 GB |
| Full Audiobook pipeline (fast path, steady state) | **2.23x** | ~5.3 GB |

- **Fast path** (`pytorch_backend.py`): when `faster-qwen3-tts` (0.3.x — 0.4+ needs transformers 5)
  imports and the device is CUDA, the backend loads `FasterQwen3TTS` (its `.model` is the stock
  `Qwen3TTSModel`, so prompt creation and the stock path still work), captures graphs at load, and routes
  single-prompt generation through it. Falls back to stock per request when the static cache
  (`VOICEBOX_FAST_QWEN_MAX_SEQ`, default 2048) cannot fit reference codes + text + `max_new_tokens`, on
  any fast-path exception, or globally with `VOICEBOX_FAST_QWEN=0`. `generate_batch` runs items one at a
  time on the fast path (faster than a stock batch) with seeds `seed, seed+1, ...`. Fast-path voice prompts
  append 0.5 s of silence to the reference (prevents the reference's last phoneme bleeding into each chunk);
  their cache key carries a `_sil05` suffix.
- **cudnn.benchmark is now opt-in** (`VOICEBOX_CUDNN_BENCHMARK=1`): with it on, the codec decoder re-tuned
  for every new chunk length and halved long-form throughput (1.09x → 2.23x after the change).
- Throughput per chapter ≈ 26 min of audio in ≈ 12 min; the 12-chapter sample zip (≈ 5.9 h) ≈ 2.7 h.

### Known limitations

- Batched items share one RNG stream on the stock path (a chunk regenerated alone will not sound identical)
  and a stock batch runs until its longest item ends; keep `batch_size` 1 when the fast path is active.
- Windows packaged-app virtualization: a server started from inside an MSIX-packaged app (e.g. a desktop
  assistant) sees `%APPDATA%` writes redirected to `%LOCALAPPDATA%\Packages\<app>\LocalCache\Roaming`, and
  `config.to_storage_path` then stores absolute paths into that private copy. Use a `--data-dir` outside
  `%APPDATA%`.
- Deleting a voice profile does not touch audiobook projects (they show no profile and refuse to start).
- Sanitizer warnings flag all-caps acronyms and spelled-letter runs on most chapters (prompts for lexicon
  entries), so `warnings_count` is rarely 0.
- The Tauri `dragDropEnabled: false` change needs a desktop rebuild; click-to-browse always works.
- Old unprefixed `.prompt` voice-cache files are ignored and stay on disk until `/cache/clear`.

### Running the tests (Python 3.12 venv)

```powershell
cd <repo root>
backend\venv\Scripts\python.exe -m pip install pytest pytest-asyncio   # if missing
backend\venv\Scripts\python.exe -m pytest backend/tests/test_script_text.py backend/tests/test_qwen_gen_kwargs.py backend/tests/test_audiobook_service.py backend/tests/test_voice_prompt_cache_unload.py -v
backend\venv\Scripts\python.exe -m ruff check backend/services/audiobook.py backend/routes/audiobook.py backend/utils/script_text.py
backend\venv\Scripts\python.exe -m backend.utils.script_text "<path>\script.zip" --out preview   # sanitizer preview
npx tsc --noEmit -p app
npx biome check app/src/components/AudiobookTab app/src/lib/hooks/useAudiobook.ts
```
