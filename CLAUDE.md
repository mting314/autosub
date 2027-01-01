# CLAUDE.md

Automatic Japanese subtitle generation and translation pipeline. Fork of `ahuei123456/autosub`, hosted at `mting314/autosub`.

## Quick Reference

- **Language**: Python 3.12+, managed with `uv`
- **CLI framework**: Typer, entry point `autosub.cli:app`
- **Run**: `uv run autosub <command>`
- **Tests**: `uv run pytest` (or `uv run pytest tests/<file>` for a subset)
- **Lint**: `uv run ruff check`

## Project Layout

```
autosub/
├── cli.py                     # Typer CLI commands
├── core/
│   ├── llm/                   # LLM provider abstraction (Vertex, Anthropic, OpenAI, OpenRouter)
│   ├── profile.py             # TOML profile loader with inheritance (extends)
│   ├── speaker_map.py         # Speaker map TOML parsing and assignment
│   └── ...
├── extensions/
│   ├── corners/               # Corner (program segment) detection
│   └── radio_discourse/       # Radio show discourse classification
├── pipeline/
│   ├── transcribe/            # Google STT (Chirp 2/3) and WhisperX backends
│   ├── format/                # Transcript → ASS subtitle formatting
│   ├── translate/             # LLM-based subtitle translation
│   ├── postprocess/           # Profile-driven editorial cleanup
│   └── report/                # HTML review report generator
profiles/                      # TOML profiles (examples/ tracked, local/ gitignored)
prompts/                       # Legacy prompt files (DEPRECATED — inline into profile TOML instead)
tests/                         # pytest test suite
```

## Pipeline

1. **Transcribe** - Extract audio, send to STT backend, produce `transcript.json`
2. **Format** - Chunk words into subtitle lines, apply timing/extensions, produce `formatted.json` + rendered `original.ass`
3. **Translate** - LLM translation of cues, produce `translated.json` + rendered `translated.ass`
4. **Postprocess** - Profile-driven cleanup, produce `postprocessed.json` + final `.ass`

Stages exchange `SubtitleDocument` JSON (`autosub/core/schemas.py`); `.ass` files are rendered byproducts, not inputs to later stages. Each document carries a `stage` marker that the next stage validates.

`autosub run` executes all four stages. Each stage can also run independently.

For multi-speaker QA, follow [AGENTS.md](AGENTS.md) and run
[`autosub qa-turns`](README.md#speaker-handoff-qa) on the edited ASS. A quick
handoff should end the outgoing subtitle exactly at the incoming start when
only padding overlaps. Keep actual simultaneous speech in separate bars.

## Key Concepts

- **Profiles**: TOML files with `extends` inheritance. Searched: `profiles/local/` > `profiles/examples/` > `profiles/`. A profile not found anywhere is a hard error (`FileNotFoundError`), not a silent warning.
- **Prompts**: Inline TOML strings inside a profile's `[translate] prompt = ...`. A profile can use either:
  - **A single string** (`prompt = """..."""`) — one fragment.
  - **A list of strings** (`prompt = ["""...""", """..."""]`) — multiple fragments concatenated, in order. Useful for layering: e.g. one block for program identity, another for shared style rules, another for unit-specific context. Fragments inherit additively through `extends` — a child profile's fragments are appended to the parent's, never replacing them.
  - **(Deprecated)** A `.md`/`.txt` file path (`prompt = "prompts/foo.md"`). Still works but emits a deprecation warning. The `prompts/` directory will be removed in a future release.
- **Extensions**: `radio_discourse` (listener mail classification) and `corners` (program segment detection) run at format/postprocess time
- **Speaker maps**: Per-project TOML files mapping diarization labels to character names/colors
- **Speaker colors**: Take Love Live colors from <https://ratius.github.io/LLS/color.html> — official
  character colors, looked up by *character* not voice actress. Never sample from artwork or guess.
  ProSeka instead reads them from `sekai-story-indexer`'s `meta.json`. See
  [`docs/speaker_colors.md`](docs/speaker_colors.md) for how the color is applied (subtitle outline,
  card banner) and why a missing one fails silently rather than erroring.
- **Config**: `config.toml` (gitignored) provides default CLI flags per stage

## Chirp 3 Backend (this branch)

- `--backend chirp_3` selects Chirp 3 transcription
- Requires Opus encoding (WAV/AAC return empty results — observed behavior, not documented)
- Audio > 18 min is split into chunks and transcribed in parallel via `ThreadPoolExecutor`
- Chirp 3 returns bogus word timestamps at internal 18-min boundaries; `_clamp_word_timestamps` fixes these before offset is applied
- SpeechAdaptation is incompatible with `enable_word_time_offsets` on **both** Chirp models, so vocabulary hints never reach a subtitle run (logged as a warning). Chirp 3 returns 404 when both are set; Chirp 2 accepts the request and silently ignores the phrases. Correct ASR misreadings with `[format.normalizer.terms]` instead
- Chirp 2 remains the default and uses WAV (pcm_s16le) encoding

## Docker Remote Execution

`scripts/remote.sh` (gitignored) runs the full pipeline on a temporary GCP VM. It handles VM creation, Docker build, video staging via GCS, pipeline execution, result download, and VM cleanup.

### Usage

```bash
./scripts/remote.sh <video_path> <autosub_command> [autosub_args...]
```

> **Prerequisite:** the deployed branch (`AUTOSUB_GIT_BRANCH`, default = current branch) must contain the `Dockerfile` — i.e. be at or merged/rebased past PR #19 (Docker support). Feature branches cut earlier will fail the remote build; merge master first or run with `AUTOSUB_GIT_BRANCH=master`. The script pre-flights this and fails fast.

### What it does

1. Uploads video to `gs://subtitling-projects/remote-staging/`
2. Creates a GCE VM (`e2-medium`, Ubuntu 24.04, 30GB disk) in `us-west1-b` — sized to the measured footprint (translate peaks ~160MB RAM / ~0% CPU; all inference is remote)
3. Ensures IAP SSH firewall rule exists, installs Docker
4. Clones the repo (current branch), copies `profiles/local/` and `prompts/local/` via scp
5. Builds the Docker image (profiles baked in via `COPY . .`)
6. Pulls video from GCS, runs the pipeline
7. Downloads outputs back to the local project directory
8. Deletes VM and cleans up GCS staging

### Flags

- `--keep-vm`: Skip VM deletion (reuse on next run, pay ~$2/month disk when stopped)
- Environment overrides: `AUTOSUB_VM_NAME`, `AUTOSUB_VM_ZONE`, `AUTOSUB_VM_MACHINE_TYPE`, `AUTOSUB_VM_DISK_SIZE`, `AUTOSUB_GIT_BRANCH`, `AUTOSUB_GIT_REPO`

### GCP config

- Project: `future-name-201021` (from `.env`)
- GCS bucket: `subtitling-projects`
- SSH: IAP tunneling (`--tunnel-through-iap`) — required on networks that block direct SSH to GCE
- VM gets `cloud-platform` scope for GCS and Vertex API access

### Filenames with special characters

The script escapes single quotes in filenames for nested shell commands (e.g. "Won't"). Tested with ProSeka AfterTalk paths.

### Example (mizu6)

```bash
./scripts/remote.sh \
  "projects/projects/Project Sekai/Reaching Out to a Tomorrow That Won't Come Unraveled Aftertalk/Reaching Out to a Tomorrow That Won't Come Unraveled.mkv" \
  run --profile proseka/n25 --backend chirp_3 \
  --start 9:30 --end 15:00 \
  --start 24:45 --end 35:45 \
  --start 37:55 --end 55:00 \
  --chunk-size 80 --llm-reasoning-effort medium --mark-chunks --save-log
```

## Conventions

- Commit messages: imperative mood, lowercase, concise
- Branch per feature - don't tangle unrelated features
- Local/user-specific files go in gitignored dirs (`profiles/local/`, `config.toml`). `prompts/local/` exists for legacy file-based prompts only — new content should be inlined directly into the profile TOML.
- `scripts/remote.sh` is gitignored (contains hardcoded GCP config)
