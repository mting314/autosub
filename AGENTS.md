# Working on autosub

Use [CLAUDE.md](CLAUDE.md) for the project layout and conventions. For a
multi-speaker subtitle QA request, run the [speaker handoff
checks](README.md#speaker-handoff-qa) on the actual delivery ASS after the
speaker and text passes, and again after any timing edits.

- For an audit, run `uv run autosub qa-turns "$ass"` and report suggested
  cuts without changing the file.
- For a cleanup or a full automated QA pass, run it with `--fix`. Inspect
  the JSON even when the command exits 1. The agent owns the remaining
  `review` items. Compare the surrounding turns, Japanese transcript and
  audio, using the speaker map to identify the bars. Resolve supported
  changes directly and preserve genuine overlap. Avoid guessing from
  duration or diarization alone.
- Rerun without `--fix` and check the diff. Report corrections, intentional
  holds, and any genuinely unresolved timestamps separately. Never claim
  a clean pass on missing evidence. Do not regenerate the edited ASS from
  an older pipeline document.
