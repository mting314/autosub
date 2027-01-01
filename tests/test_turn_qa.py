import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from autosub.cli import app
from autosub.core.schemas import SubtitleCue, TranscribedWord
from autosub.pipeline.format.timing import check_display_invariants
from autosub.pipeline.postprocess.main import _repair_cross_slot_turn_overlaps
from autosub.tools.turn_qa import qa_turns


SPEAKERS = {
    "0": {"name": "Rina", "slot": 1},
    "1": {"name": "Minori", "slot": 2},
}
FIRST = r"Dialogue: 0,0:17:47.58,0:17:48.34,Minori,host,0,0,0,,{\i1}Like...{\i0}"
SECOND = (
    "Dialogue: 0,0:17:48.16,0:17:50.80,Rina,host,0,0,0,,Oh, uh... not a meister, but..."
)
WORDS = [
    {"speaker": "1", "word": "なんか", "start_time": 1067.84, "end_time": 1068.04},
    {"speaker": "0", "word": "あ", "start_time": 1068.16, "end_time": 1068.20},
]


def episode(tmp_path: Path, first=FIRST, second=SECOND, words=WORDS):
    ass = tmp_path / "Episode 72_final.ass"
    # Physical line numbers matter. Keep comments, CRLF, overrides and unsorted events.
    ass.write_bytes(
        ("\ufeff[Events]\r\n" + second + "\r\nComment: note\r\n" + first).encode()
    )
    (tmp_path / "speaker_map.toml").write_text(
        '[speakers."0"]\nname="Rina"\nslot=1\n[speakers."1"]\nname="Minori"\nslot=2\n'
    )
    if words is not None:
        (tmp_path / "Episode 72_transcript.json").write_text(
            json.dumps({"words": words})
        )
    return ass


def test_episode_72_check_fix_and_recheck(tmp_path):
    ass = episode(tmp_path)
    original = ass.read_bytes()
    runner = CliRunner()
    cmd = ["qa-turns", str(ass)]
    check = runner.invoke(app, cmd)
    assert check.exit_code == 1, check.output
    (finding,) = json.loads(check.stdout)["turns"]
    assert finding["status"] == "fixable"
    assert (finding["line"], finding["next_line"], finding["overlap_ms"]) == (4, 2, 180)
    assert ass.read_bytes() == original
    fix = runner.invoke(app, [*cmd, "--fix"])
    assert fix.exit_code == 0, fix.output
    assert json.loads(fix.stdout)["turns"][0]["status"] == "fixed"
    expected = original.replace(b"17:48.34", b"17:48.16")
    assert ass.read_bytes() == expected
    assert runner.invoke(app, cmd).exit_code == 0
    assert qa_turns(ass, fix=True)["turns"] == []
    assert ass.read_bytes() == expected


@pytest.mark.parametrize(
    "first,words,status",
    [
        (FIRST, None, "review"),
        (FIRST, WORDS[1:], "review"),
        (FIRST, [dict(WORDS[0], end_time=1068.22), WORDS[1]], "preserved"),
        (FIRST, [WORDS[0], dict(WORDS[1], start_time=1068.0)], "preserved"),
        (FIRST.replace("47.58", "47.70"), WORDS, "review"),
        (FIRST.replace("Like...", "Way too long for this cut."), WORDS, "review"),
    ],
)
def test_no_unsafe_truncation(tmp_path, first, words, status):
    ass = episode(tmp_path, first=first, words=words)
    original = ass.read_bytes()
    result = qa_turns(ass, fix=True)
    assert result["turns"][0]["status"] == status
    assert result["ok"] == (status == "preserved")
    assert ass.read_bytes() == original


def test_no_reopening_held_bar_or_cutting_unison(tmp_path):
    ass = episode(tmp_path)
    with ass.open("a") as out:
        out.write("\nDialogue: 0,0:17:48.34,0:17:52.00,Minori,host,0,0,0,,Continuing\n")
    assert qa_turns(ass, fix=True)["turns"] == []
    for second in [SECOND.replace("48.16", "47.58"), SECOND.replace("50.80", "48.28")]:
        ass = episode(tmp_path, second=second)
        assert qa_turns(ass, fix=True)["turns"] == []


def test_same_slot_is_still_a_display_violation(tmp_path):
    ass = episode(tmp_path, second=SECOND.replace("Rina", "Alias"))
    with (tmp_path / "speaker_map.toml").open("a") as out:
        out.write('[speakers."2"]\nname="Alias"\nslot=2\n')
    result = qa_turns(ass, fix=True)
    assert not result["ok"]
    assert result["display_violations"][0]["kind"] == "overlap"
    assert result["turns"] == []


def test_configured_floor_beats_padding_cut(tmp_path):
    ass = episode(tmp_path)
    original = ass.read_bytes()
    result = qa_turns(ass, fix=True, min_duration_ms=700)
    assert result["turns"][0]["status"] == "review"
    assert ass.read_bytes() == original


def test_no_unrelated_episode_fallback(tmp_path):
    ass = episode(tmp_path)
    unrelated = tmp_path / "Episode 73_transcript.json"
    (tmp_path / "Episode 72_transcript.json").rename(unrelated)
    original = ass.read_bytes()
    result = qa_turns(ass, fix=True)
    assert result["transcript"] is None
    assert result["turns"][0]["status"] == "review"
    assert ass.read_bytes() == original


def test_fix_does_not_change_other_lines_or_mask_pending_review(tmp_path):
    ass = episode(tmp_path)
    with ass.open("a") as out:
        out.write(
            "\n" + FIRST.replace("17:", "18:") + "\n" + SECOND.replace("17:", "18:")
        )
    result = qa_turns(ass, fix=True)
    assert [t["status"] for t in result["turns"]] == ["fixed", "review"]
    assert not result["ok"]
    assert "0:18:48.34" in ass.read_text()
    assert "0:17:48.34" not in ass.read_text()


def test_a_refused_cut_is_reported_and_does_not_block_other_cuts(tmp_path):
    # A third speaker cuts in before Minori resumes, so the held-bar rule does not
    # apply, and ending "Like..." at 17:48.16 would open a 180ms flash gap before
    # Minori's next line. A valid handoff a minute later must still be fixed.
    ass = episode(tmp_path)
    with ass.open("a") as out:
        out.write(
            "\nDialogue: 0,0:17:48.25,0:17:49.00,Alias,host,0,0,0,,Hm?"
            "\nDialogue: 0,0:17:48.34,0:17:52.00,Minori,host,0,0,0,,Continuing"
            "\n" + FIRST.replace("17:", "18:") + "\n" + SECOND.replace("17:", "18:")
        )
    with (tmp_path / "speaker_map.toml").open("a") as out:
        out.write('[speakers."2"]\nname="Alias"\nslot=3\n')
    words = [
        *WORDS,
        *(
            dict(w, start_time=w["start_time"] + 60, end_time=w["end_time"] + 60)
            for w in WORDS
        ),
    ]
    (tmp_path / "Episode 72_transcript.json").write_text(json.dumps({"words": words}))

    audit = qa_turns(ass)
    assert [(t["line"], t["status"]) for t in audit["turns"]] == [
        (4, "review"),
        (7, "fixable"),
    ]
    assert audit["turns"][0]["reason"] == "would introduce a display violation"

    result = qa_turns(ass, fix=True)
    assert [t["status"] for t in result["turns"]] == ["review", "fixed"]
    text = ass.read_text()
    assert "0:17:47.58,0:17:48.34" in text  # refused cut left as it was
    assert "0:18:47.58,0:18:48.16" in text  # the valid cut still landed


def test_pipeline_flags_and_repairs_the_same_turn():
    cues = [
        SubtitleCue(
            id=str(i),
            speaker=word["speaker"],
            start_time=start,
            end_time=end,
            source_text="",
            final_text="x",
            words=[TranscribedWord(**word)],
        )
        for i, (word, start, end) in enumerate(
            zip(WORDS, [1067.58, 1068.16], [1068.34, 1070.80])
        )
    ]
    (issue,) = check_display_invariants(cues, speaker_map=SPEAKERS)
    assert (issue.kind, issue.cue_id) == ("handoff", "0")
    assert cues[0].end_time == 1068.34
    _repair_cross_slot_turn_overlaps(cues, speaker_map=SPEAKERS, min_duration_ms=500)
    assert cues[0].end_time == cues[1].start_time == 1068.16
