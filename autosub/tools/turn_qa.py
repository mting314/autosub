"""Check edited speaker-bar ASS files without re-rendering or trusting stale cue IDs."""

import re
import shutil
import tempfile
from pathlib import Path

from autosub.core.schemas import SubtitleCue, TranscriptionResult
from autosub.core.speaker_map import build_slot_lookup, load_speaker_map
from autosub.core.utils import parse_timestamp
from autosub.pipeline.format.timing import check_display_invariants, quick_turns
from autosub.pipeline.translate.linebreak import strip_tags


def _read_dialogue(lines: list[str], slots: dict[str, int]) -> list[SubtitleCue]:
    cues = []
    for number, line in enumerate(lines, 1):
        if not line.startswith("Dialogue:"):
            continue
        fields = line.split(",", 9)
        if len(fields) != 10:
            raise ValueError(f"Malformed ASS dialogue on line {number}")
        start, end, style = (field.strip() for field in fields[1:4])
        text = strip_tags(fields[9]).replace(r"\N", " ").strip()
        if style not in slots or not text or re.search(r"\\p[1-9]", fields[9]):
            continue
        if not all(
            re.fullmatch(r"\d+:\d\d:\d\d\.\d\d", stamp) for stamp in (start, end)
        ):
            raise ValueError(f"Invalid ASS timestamps on line {number}")
        cues.append(
            SubtitleCue(
                id=str(number),
                speaker=style,
                start_time=parse_timestamp(start),
                end_time=parse_timestamp(end),
                source_text="",
                final_text=text,
            )
        )
    if not cues:
        raise ValueError("No dialogue matched the speaker map")
    return cues


def _attach_words(
    cues: list[SubtitleCue], transcript: Path, slots: dict[str, int]
) -> None:
    """Match by slot and interval. Edits can split, merge and reorder ASS events."""
    words = TranscriptionResult.model_validate_json(transcript.read_bytes()).words
    by_slot: dict[int, list[SubtitleCue]] = {}
    for cue in cues:
        by_slot.setdefault(slots[cue.speaker or ""], []).append(cue)
    for group in by_slot.values():
        group.sort(key=lambda c: c.start_time, reverse=True)
    for word in sorted(words, key=lambda w: w.start_time):
        if word.speaker not in slots or word.end_time <= word.start_time:
            continue
        group = by_slot.get(slots[word.speaker], [])
        while group and group[-1].end_time <= word.start_time:
            group.pop()
        # Include a word already in progress when a subtitle comes on.
        if group and group[-1].start_time < word.end_time:
            group[-1].words.append(word)


def qa_turns(
    ass: Path,
    *,
    transcript: Path | None = None,
    speaker_map: Path | None = None,
    fix: bool = False,
    min_duration_ms: int = 500,
) -> dict:
    """Only shorten confirmed padding. Never move a start or rewrite ASS metadata."""
    speakers = load_speaker_map(speaker_map or ass.with_name("speaker_map.toml"))
    slots = build_slot_lookup(speakers)
    if len(set(slots.values())) < 2:
        raise ValueError("Turn QA requires at least two speaker slots")
    if transcript is None:
        stem = re.sub(r"_(final|translated|original|postprocessed)$", "", ass.stem)
        companion = ass.with_name(f"{stem}_transcript.json")
        if companion.is_file():
            transcript = companion

    ass = ass.resolve(strict=True)
    original = ass.read_bytes()
    lines = original.decode("utf-8").splitlines(keepends=True)
    cues = _read_dialogue(lines, slots)
    if transcript is not None:
        _attach_words(cues, transcript, slots)

    def check(items: list[SubtitleCue]):
        return check_display_invariants(
            items, speaker_map=speakers, min_duration_ms=min_duration_ms
        )

    def new_violations(candidate: list[str]) -> set[tuple[str, str]]:
        # Keyed by kind and cue, not the message: widening a gap that is already
        # reported is not a new problem, a gap that did not exist before is.
        after = check(_read_dialogue(candidate, slots))
        return {(v.kind, v.cue_id) for v in after} - known

    issues = check(cues)
    confirmed = {v.cue_id for v in issues if v.kind == "handoff"}
    display = [v for v in issues if v.kind != "handoff"]
    known = {(v.kind, v.cue_id) for v in display}
    findings = []
    for left, right in quick_turns(cues, slots):
        i, j = int(left.id), int(right.id)
        cut = right.start_time
        duration = round((cut - left.start_time) * 1000)
        speech_end = max((w.end_time for w in left.words), default=None)
        speech_start = min((w.start_time for w in right.words), default=None)
        cut_stamp = lines[j - 1].split(",", 2)[1].strip()
        finding = {
            "line": i,
            "next_line": j,
            "outgoing": [left.speaker, left.final_text],
            "incoming": [right.speaker, right.final_text],
            "speech_end_s": speech_end,
            "speech_start_s": speech_start,
            "old_end": lines[i - 1].split(",", 3)[2],
            "cut": cut_stamp,
            "overlap_ms": round((left.end_time - cut) * 1000),
            "status": "review",
        }
        if speech_end is None or speech_start is None:
            reason = "missing speaker word timings"
        elif left.id not in confirmed:
            if speech_start < speech_end:
                finding["status"] = "preserved"
                reason = "overlapping speech"
            else:
                reason = "word timings do not confirm this cut"
        elif duration < min_duration_ms:
            reason = "would flash below the minimum duration"
        elif len(left.final_text or "") * 1000 > 30 * duration:
            reason = "would exceed 30 characters per second"
        else:
            # Validate each cut on its own serialized result, in the audit too, so
            # "fixable" means --fix will apply it and one refused cut never holds
            # back the others. A shortened end can reopen a flash gap in the
            # first speaker's bar, even with the other bar occupied.
            parts = lines[i - 1].split(",", 3)
            parts[2] = parts[2].replace(parts[2].strip(), cut_stamp)
            trial = [*lines[: i - 1], ",".join(parts), *lines[i:]]
            if new_violations(trial):
                reason = "would introduce a display violation"
            else:
                reason = "trailing padding"
                finding["status"] = "fixed" if fix else "fixable"
                if fix:
                    lines = trial
        findings.append({**finding, "reason": reason})

    if fix and any(f["status"] == "fixed" for f in findings):
        # Accepted cuts were each checked against the cuts before them, so this
        # should never fire; it guards the file against a logic error.
        if new_violations(lines):
            raise ValueError(
                "Proposed cuts introduce display violations. ASS unchanged."
            )
        display = check(_read_dialogue(lines, slots))
        with tempfile.TemporaryDirectory(dir=ass.parent) as tmp:
            replacement = Path(tmp) / ass.name
            replacement.write_bytes("".join(lines).encode("utf-8"))
            shutil.copymode(ass, replacement)
            if ass.read_bytes() != original:
                raise ValueError("ASS changed during QA. Re-run on the current file.")
            replacement.replace(ass)

    return {
        "ok": not display
        and all(f["status"] in ("preserved", "fixed") for f in findings),
        "dialogue_count": len(cues),
        "transcript": str(transcript) if transcript else None,
        "display_violations": [v._asdict() for v in display],
        "turns": findings,
    }
