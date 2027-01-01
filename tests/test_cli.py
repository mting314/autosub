import json
import logging
import os
import autosub.cli as cli_module
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from typer.testing import CliRunner

from autosub.cli import app
from autosub.core.llm import ReasoningEffort


_cli_env = {"NO_COLOR": "1", "TERM": "dumb"} if os.environ.get("CI") else {}
runner = CliRunner(env=_cli_env)


def _write_minimal_ass(path):
    path.write_text(
        "\n".join(
            [
                "[Script Info]",
                "Title: Test",
                "ScriptType: v4.00+",
                "",
                "[V4+ Styles]",
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
                "Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1",
                "",
                "[Events]",
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
                "Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,こんにちは",
            ]
        ),
        encoding="utf-8",
    )


def test_transcribe_help_includes_backend_options():
    result = runner.invoke(app, ["transcribe", "--help"])

    assert result.exit_code == 0
    assert "--speakers" in result.output
    assert "--backend" in result.output
    assert "--whisper-model" in result.output


def test_translate_help_uses_chunk_size_only():
    result = runner.invoke(app, ["translate", "--help"])

    assert result.exit_code == 0
    assert "--chunk-size" in result.output
    assert "--no-chunk" not in result.output
    assert "--model" in result.output
    assert "--llm-provider" in result.output
    assert "--llm-reasoning" in result.output
    assert "--llm-location" in result.output


def test_run_help_hides_advanced_translation_knobs():
    result = runner.invoke(app, ["run", "--help"])

    assert result.exit_code == 0
    assert "--engine" not in result.output
    assert "--no-chunk" not in result.output
    assert "--model" in result.output
    assert "--backend" in result.output
    assert "--whisper-model" in result.output
    assert "--llm-provider" in result.output
    assert "--llm-reasoning" in result.output
    assert "--chunk-size" in result.output
    assert "--start" in result.output
    assert "--end" in result.output


def test_translate_model_infers_provider_and_engine(tmp_path, monkeypatch):
    input_ass = tmp_path / "original.ass"
    _write_minimal_ass(input_ass)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")

    captured: dict[str, object] = {}

    def fake_translate_subtitles(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(
        cli_module.translate_module, "translate_subtitles", fake_translate_subtitles
    )

    result = runner.invoke(
        app, ["translate", str(input_ass), "--model", "claude-sonnet-4-6"]
    )

    assert result.exit_code == 0
    assert captured["engine"] == "vertex"
    assert captured["provider"] == "anthropic"
    assert captured["model"] == "claude-sonnet-4-6"


def test_translate_model_rejects_cloud_v3(tmp_path):
    input_ass = tmp_path / "original.ass"
    _write_minimal_ass(input_ass)

    result = runner.invoke(
        app,
        ["translate", str(input_ass), "--engine", "cloud-v3", "--model", "gpt-5-mini"],
    )

    assert result.exit_code == 2
    assert "--model cannot be used with --engine cloud-v3" in result.output


def test_run_model_infers_provider(tmp_path, monkeypatch):
    video_path = tmp_path / "video.mp4"
    video_path.write_text("fake", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        cli_module.transcribe_main, "transcribe", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        cli_module.format_module, "format_subtitles", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        cli_module.postprocess_module,
        "postprocess_subtitles",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        cli_module.translate_module,
        "translate_subtitles",
        lambda *args, **kwargs: captured.update(kwargs),
    )

    result = runner.invoke(app, ["run", str(video_path), "--model", "gpt-5-mini"])

    assert result.exit_code == 0
    assert captured["provider"] == "openai"
    assert captured["model"] == "gpt-5-mini"


def test_format_accepts_multiple_input_transcripts(tmp_path, monkeypatch):
    transcript_a = tmp_path / "transcript_a.json"
    transcript_b = tmp_path / "transcript_b.json"
    output_path = tmp_path / "merged.ass"
    transcript_a.write_text(json.dumps({"words": []}), encoding="utf-8")
    transcript_b.write_text(json.dumps({"words": []}), encoding="utf-8")

    captured_args: tuple[object, ...] | None = None
    captured_kwargs: dict[str, object] = {}

    def fake_format_subtitles(*args, **kwargs):
        nonlocal captured_args
        captured_args = args
        captured_kwargs.update(kwargs)

    monkeypatch.setattr(
        cli_module.format_module, "format_subtitles", fake_format_subtitles
    )

    result = runner.invoke(
        app,
        ["format", str(transcript_a), str(transcript_b), "--out", str(output_path)],
    )

    assert result.exit_code == 0
    assert captured_args is not None
    assert cast(list[Path], captured_args[0]) == [transcript_a, transcript_b]
    assert captured_args[1] == output_path
    assert captured_kwargs["timing_config"] == {}
    assert captured_kwargs["extensions_config"] == {}
    assert captured_kwargs["normalizer_config"] == {}


def test_run_uses_stage_grouped_profile_settings(tmp_path, monkeypatch):
    video_path = tmp_path / "video.mp4"
    video_path.write_text("fake", encoding="utf-8")
    format_kwargs: dict[str, object] = {}
    translate_kwargs: dict[str, object] = {}
    postprocess_kwargs: dict[str, object] = {}

    monkeypatch.setattr(
        cli_module.transcribe_main, "transcribe", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        cli_module.format_module,
        "format_subtitles",
        lambda *args, **kwargs: format_kwargs.update(kwargs),
    )
    monkeypatch.setattr(
        cli_module.translate_module,
        "translate_subtitles",
        lambda *args, **kwargs: translate_kwargs.update(kwargs),
    )
    monkeypatch.setattr(
        cli_module.postprocess_module,
        "postprocess_subtitles",
        lambda *args, **kwargs: postprocess_kwargs.update(kwargs),
    )
    monkeypatch.setattr(
        cli_module,
        "load_unified_profile",
        lambda profile: {
            "transcribe": {"vocab": ["鈴原希実"]},
            "format": {
                "min_duration_ms": 900,
                "extensions": {"radio_discourse": {"enabled": True}},
                "replacements": {"鈴原のぞみ": "鈴原希実"},
            },
            "translate": {
                "prompt": ["Keep honorifics consistent."],
                "glossary": {"鈴原希実": "Suzuhara Nozomi"},
            },
            "postprocess": {"extensions": {"radio_discourse": {"enabled": False}}},
        },
    )

    result = runner.invoke(app, ["run", str(video_path), "--profile", "test_profile"])

    assert result.exit_code == 0
    assert format_kwargs["timing_config"] == {"min_duration_ms": 900}
    assert format_kwargs["extensions_config"] == {"radio_discourse": {"enabled": True}}
    assert format_kwargs["normalizer_config"] == {
        "engine": "exact",
        "replacements": {"鈴原のぞみ": "鈴原希実"},
    }
    assert (
        cast(str, translate_kwargs["system_prompt"])
        == 'Keep honorifics consistent.\n\nGlossary (Always translate these exact phrases):\n- "鈴原希実" -> "Suzuhara Nozomi"\n'
    )
    assert postprocess_kwargs["extensions_config"] == {
        "radio_discourse": {"enabled": False}
    }
    assert translate_kwargs["min_duration_ms"] == 900
    assert postprocess_kwargs["min_duration_ms"] == 900


def test_standalone_translate_and_postprocess_forward_profile_min_duration_ms(
    tmp_path, monkeypatch
):
    formatted_json = tmp_path / "formatted.json"
    formatted_json.write_text('{"stage": "formatted", "cues": []}', encoding="utf-8")
    translated_json = tmp_path / "translated.json"
    translated_json.write_text('{"stage": "translated", "cues": []}', encoding="utf-8")

    translate_kwargs: dict[str, object] = {}
    postprocess_kwargs: dict[str, object] = {}

    monkeypatch.setattr(
        cli_module.translate_module,
        "translate_subtitles",
        lambda *args, **kwargs: translate_kwargs.update(kwargs),
    )
    monkeypatch.setattr(
        cli_module.postprocess_module,
        "postprocess_subtitles",
        lambda *args, **kwargs: postprocess_kwargs.update(kwargs),
    )
    monkeypatch.setattr(
        cli_module,
        "load_unified_profile",
        lambda profile: {"format": {"min_duration_ms": 750}},
    )

    res_t = runner.invoke(
        app, ["translate", str(formatted_json), "--profile", "test_profile"]
    )
    res_p = runner.invoke(
        app, ["postprocess", str(translated_json), "--profile", "test_profile"]
    )

    assert res_t.exit_code == 0
    assert res_p.exit_code == 0
    assert translate_kwargs["min_duration_ms"] == 750
    assert postprocess_kwargs["min_duration_ms"] == 750


def test_translate_model_falls_back_to_openrouter_when_only_openrouter_key_exists(
    tmp_path, monkeypatch
):
    input_ass = tmp_path / "original.ass"
    _write_minimal_ass(input_ass)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter")

    captured: dict[str, object] = {}

    def fake_translate_subtitles(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(
        cli_module.translate_module, "translate_subtitles", fake_translate_subtitles
    )

    result = runner.invoke(app, ["translate", str(input_ass), "--model", "gpt-5-mini"])

    assert result.exit_code == 0
    assert captured["engine"] == "vertex"
    assert captured["provider"] == "openrouter"
    assert captured["model"] == "openai/gpt-5-mini"


def test_translate_accepts_openrouter_native_model_id(tmp_path, monkeypatch):
    input_ass = tmp_path / "original.ass"
    _write_minimal_ass(input_ass)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter")

    captured: dict[str, object] = {}

    def fake_translate_subtitles(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(
        cli_module.translate_module, "translate_subtitles", fake_translate_subtitles
    )

    result = runner.invoke(
        app,
        ["translate", str(input_ass), "--model", "qwen/qwen3.6-plus:free"],
    )

    assert result.exit_code == 0
    assert captured["engine"] == "vertex"
    assert captured["provider"] == "openrouter"
    assert captured["model"] == "qwen/qwen3.6-plus:free"


def test_extract_format_profile_config_rejects_llm_normalizer_with_replacements():
    profile_data = {
        "format": {
            "normalizer": {"engine": "llm", "terms": [{"value": "鈴原希実"}]},
            "replacements": {"鈴原のぞみ": "鈴原希実"},
        }
    }

    try:
        cli_module._extract_format_profile_config(profile_data)
    except ValueError as exc:
        assert "[format.replacements] cannot be combined" in str(exc)
    else:
        raise AssertionError("Expected ValueError for conflicting normalizer config.")


def test_transcribe_supports_multiple_ranges(tmp_path, monkeypatch):
    video_path = tmp_path / "video.mp4"
    video_path.write_text("fake", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_transcribe(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(words=[])

    monkeypatch.setattr(cli_module.transcribe_main, "transcribe", fake_transcribe)

    result = runner.invoke(
        app,
        [
            "transcribe",
            str(video_path),
            "--start",
            "0",
            "--start",
            "15",
            "--end",
            "5",
            "--end",
            "20",
        ],
    )

    assert result.exit_code == 0
    assert captured["time_ranges"] == [("0", "5"), ("15", "20")]


def test_transcribe_supports_whisperx_backend_options(tmp_path, monkeypatch):
    video_path = tmp_path / "video.mp4"
    video_path.write_text("fake", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_transcribe(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(words=[])

    monkeypatch.setattr(cli_module.transcribe_main, "transcribe", fake_transcribe)

    result = runner.invoke(
        app,
        [
            "transcribe",
            str(video_path),
            "--backend",
            "whisperx",
            "--whisper-model",
            "medium",
            "--whisper-device",
            "cuda",
            "--whisper-compute-type",
            "float16",
            "--whisper-batch-size",
            "8",
            "--whisper-diarize",
            "--whisper-hf-token",
            "hf-token",
        ],
    )

    assert result.exit_code == 0
    assert captured["transcription_backend"] == "whisperx"
    assert captured["whisper_model"] == "medium"
    assert captured["whisper_device"] == "cuda"
    assert captured["whisper_compute_type"] == "float16"
    assert captured["whisper_batch_size"] == 8
    assert captured["whisper_diarize"] is True
    assert captured["whisper_hf_token"] == "hf-token"


def test_transcribe_logs_exception_type_for_empty_timeout_error(
    tmp_path, monkeypatch, caplog
):
    video_path = tmp_path / "video.mp4"
    video_path.write_text("fake", encoding="utf-8")

    def fail_transcribe(*args, **kwargs):
        raise TimeoutError()

    monkeypatch.setattr(cli_module.transcribe_main, "transcribe", fail_transcribe)

    with caplog.at_level(logging.ERROR):
        result = runner.invoke(app, ["transcribe", str(video_path)])

    assert result.exit_code == 1
    assert any(
        "Error during transcription (TimeoutError)" in record.getMessage()
        for record in caplog.records
    )


def test_transcribe_rejects_mismatched_multiple_ranges(tmp_path):
    video_path = tmp_path / "video.mp4"
    video_path.write_text("fake", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "transcribe",
            str(video_path),
            "--start",
            "0",
            "--start",
            "15",
            "--end",
            "5",
        ],
    )

    assert result.exit_code == 2
    assert "the number of starts and ends must match" in result.output


def test_translate_uses_default_config_when_flags_are_absent(tmp_path, monkeypatch):
    input_ass = tmp_path / "original.ass"
    _write_minimal_ass(input_ass)
    (tmp_path / "config.toml").write_text(
        "\n".join(
            [
                "[translate]",
                'llm_provider = "openai"',
                'reasoning_effort = "low"',
                "bilingual = true",
                "chunk_size = 12",
                'target = "fr"',
                'llm_location = "us-central1"',
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    captured: dict[str, object] = {}

    monkeypatch.setattr(
        cli_module.translate_module,
        "translate_subtitles",
        lambda *args, **kwargs: captured.update(kwargs),
    )

    result = runner.invoke(app, ["translate", str(input_ass)])

    assert result.exit_code == 0
    assert captured["provider"] == "openai"
    assert captured["reasoning_effort"] == ReasoningEffort.LOW
    assert captured["bilingual"] is True
    assert captured["chunk_size"] == 12
    assert captured["target_lang"] == "fr"
    assert captured["location"] == "us-central1"


def test_translate_command_line_flags_override_default_config(tmp_path, monkeypatch):
    input_ass = tmp_path / "original.ass"
    _write_minimal_ass(input_ass)
    (tmp_path / "config.toml").write_text(
        "\n".join(
            [
                "[translate]",
                'llm_provider = "openai"',
                'reasoning_effort = "low"',
                "bilingual = true",
                "chunk_size = 12",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    captured: dict[str, object] = {}

    monkeypatch.setattr(
        cli_module.translate_module,
        "translate_subtitles",
        lambda *args, **kwargs: captured.update(kwargs),
    )

    result = runner.invoke(
        app,
        [
            "translate",
            str(input_ass),
            "--llm-provider",
            "anthropic",
            "--replace",
            "--chunk-size",
            "4",
            "--vertex-reasoning-effort",
            "high",
        ],
    )

    assert result.exit_code == 0
    assert captured["provider"] == "anthropic"
    assert captured["bilingual"] is False
    assert captured["chunk_size"] == 4
    assert captured["reasoning_effort"] == ReasoningEffort.HIGH


def test_no_config_ignores_default_config_file(tmp_path, monkeypatch):
    input_ass = tmp_path / "original.ass"
    _write_minimal_ass(input_ass)
    (tmp_path / "config.toml").write_text(
        "\n".join(
            [
                "[translate]",
                'llm_provider = "openai"',
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    captured: dict[str, object] = {}

    monkeypatch.setattr(
        cli_module.translate_module,
        "translate_subtitles",
        lambda *args, **kwargs: captured.update(kwargs),
    )

    result = runner.invoke(app, ["--no-config", "translate", str(input_ass)])

    assert result.exit_code == 0
    assert captured["provider"] == "google-vertex"


def test_run_inherits_stage_defaults_without_run_section(tmp_path, monkeypatch):
    video_path = tmp_path / "video.mp4"
    video_path.write_text("fake", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    (tmp_path / "config.toml").write_text(
        "\n".join(
            [
                "[transcribe]",
                'language = "en-US"',
                'vocab = ["idol", "seiyuu"]',
                'backend = "whisperx"',
                'whisper_model = "medium"',
                'whisper_device = "cuda"',
                'whisper_compute_type = "float16"',
                "whisper_batch_size = 8",
                "whisper_diarize = true",
                'whisper_hf_token = "hf-token"',
                'start = "00:01:00"',
                'end = "00:02:00"',
                "",
                "[translate]",
                'llm_provider = "openai"',
                'model = "gpt-5-mini"',
                'reasoning_effort = "low"',
                "bilingual = true",
                "chunk_size = 7",
                'target = "fr"',
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    transcribe_args = None
    transcribe_kwargs = None
    captured_translate: dict[str, object] = {}

    def fake_transcribe(*args, **kwargs):
        nonlocal transcribe_args, transcribe_kwargs
        transcribe_args = args
        transcribe_kwargs = kwargs

    monkeypatch.setattr(
        cli_module.transcribe_main,
        "transcribe",
        fake_transcribe,
    )
    monkeypatch.setattr(
        cli_module.format_module, "format_subtitles", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        cli_module.postprocess_module,
        "postprocess_subtitles",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        cli_module.translate_module,
        "translate_subtitles",
        lambda *args, **kwargs: captured_translate.update(kwargs),
    )

    result = runner.invoke(app, ["run", str(video_path)])

    assert result.exit_code == 0
    assert transcribe_args is not None
    assert transcribe_kwargs is not None
    assert transcribe_args[2] == "en-US"
    assert transcribe_args[3] == ["idol", "seiyuu"]
    assert transcribe_kwargs["transcription_backend"] == "whisperx"
    assert transcribe_kwargs["whisper_model"] == "medium"
    assert transcribe_kwargs["whisper_device"] == "cuda"
    assert transcribe_kwargs["whisper_compute_type"] == "float16"
    assert transcribe_kwargs["whisper_batch_size"] == 8
    assert transcribe_kwargs["whisper_diarize"] is True
    assert transcribe_kwargs["whisper_hf_token"] == "hf-token"
    assert transcribe_kwargs["time_ranges"] == [("00:01:00", "00:02:00")]
    assert captured_translate["provider"] == "openai"
    assert captured_translate["model"] == "gpt-5-mini"
    assert captured_translate["reasoning_effort"] == ReasoningEffort.LOW
    assert captured_translate["bilingual"] is True
    assert captured_translate["chunk_size"] == 7
    assert captured_translate["target_lang"] == "fr"


def test_run_supports_multiple_transcription_ranges(tmp_path, monkeypatch):
    video_path = tmp_path / "video.mp4"
    video_path.write_text("fake", encoding="utf-8")

    captured_transcribe: dict[str, object] = {}

    def fake_transcribe(*args, **kwargs):
        captured_transcribe.update(kwargs)

    monkeypatch.setattr(cli_module.transcribe_main, "transcribe", fake_transcribe)
    monkeypatch.setattr(
        cli_module.format_module, "format_subtitles", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        cli_module.postprocess_module,
        "postprocess_subtitles",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        cli_module.translate_module,
        "translate_subtitles",
        lambda *args, **kwargs: None,
    )

    result = runner.invoke(
        app,
        [
            "run",
            str(video_path),
            "--start",
            "0",
            "--start",
            "15",
            "--end",
            "5",
            "--end",
            "20",
        ],
    )

    assert result.exit_code == 0
    assert captured_transcribe["time_ranges"] == [("0", "5"), ("15", "20")]


def test_run_supports_whisperx_backend_options(tmp_path, monkeypatch):
    video_path = tmp_path / "video.mp4"
    video_path.write_text("fake", encoding="utf-8")

    captured_transcribe: dict[str, object] = {}

    def fake_transcribe(*args, **kwargs):
        captured_transcribe.update(kwargs)

    monkeypatch.setattr(cli_module.transcribe_main, "transcribe", fake_transcribe)
    monkeypatch.setattr(
        cli_module.format_module, "format_subtitles", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        cli_module.postprocess_module,
        "postprocess_subtitles",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        cli_module.translate_module,
        "translate_subtitles",
        lambda *args, **kwargs: None,
    )

    result = runner.invoke(
        app,
        [
            "run",
            str(video_path),
            "--backend",
            "whisperx",
            "--whisper-model",
            "medium",
            "--whisper-device",
            "cuda",
            "--whisper-compute-type",
            "float16",
            "--whisper-batch-size",
            "8",
            "--whisper-diarize",
            "--whisper-hf-token",
            "hf-token",
        ],
    )

    assert result.exit_code == 0
    assert captured_transcribe["transcription_backend"] == "whisperx"
    assert captured_transcribe["whisper_model"] == "medium"
    assert captured_transcribe["whisper_device"] == "cuda"
    assert captured_transcribe["whisper_compute_type"] == "float16"
    assert captured_transcribe["whisper_batch_size"] == 8
    assert captured_transcribe["whisper_diarize"] is True
    assert captured_transcribe["whisper_hf_token"] == "hf-token"


# --- hardsub ---


def test_hardsub_lone_start_rejected(tmp_path):
    video_path = tmp_path / "video.mp4"
    video_path.write_text("fake", encoding="utf-8")
    input_ass = tmp_path / "subs.ass"
    _write_minimal_ass(input_ass)

    result = runner.invoke(
        app,
        ["hardsub", str(video_path), "--ass", str(input_ass), "--start", "0:10:00"],
    )

    assert result.exit_code == 2
    assert "must be provided" in result.output and "together" in result.output


def test_hardsub_passes_paired_segments(tmp_path, monkeypatch):
    video_path = tmp_path / "video.mp4"
    video_path.write_text("fake", encoding="utf-8")
    input_ass = tmp_path / "subs.ass"
    _write_minimal_ass(input_ass)
    captured: dict[str, object] = {}

    from autosub.pipeline.hardsub import main as hardsub_module

    monkeypatch.setattr(
        hardsub_module,
        "hardsub_video",
        lambda *args, **kwargs: captured.update(segments=kwargs.get("segments")),
    )

    result = runner.invoke(
        app,
        [
            "hardsub", str(video_path), "--ass", str(input_ass),
            "--start", "0:10:00", "--end", "0:11:00",
            "--start", "0:20:00", "--end", "0:21:00",
        ],
    )

    assert result.exit_code == 0
    assert captured["segments"] == [("0:10:00", "0:11:00"), ("0:20:00", "0:21:00")]


def _write_slot_speaker_map(path):
    path.write_text(
        "\n".join(
            [
                '[speakers."0"]',
                'name = "Date Sayuri"',
                'character = "Shibuya Kanon"',
                'color = "#FF9E00"',
                "slot = 1",
                "",
                '[speakers."1"]',
                'name = "Liyuu"',
                'character = "Tang Keke"',
                'color = "#00A3E0"',
                "slot = 2",
            ]
        ),
        encoding="utf-8",
    )


def _write_legacy_pos_ass(path):
    """An episode rendered before the slot moved into the style."""
    path.write_text(
        "\n".join(
            [
                "[Script Info]",
                "ScriptType: v4.00+",
                "PlayResX: 1920",
                "PlayResY: 1080",
                "",
                "[V4+ Styles]",
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
                "Style: Date Sayuri,Lato ExtraBold,70,&H00FFFFFF,&H000000FF,&H00009EFF,&H00000000,-1,0,0,0,100,100,0,0,1,2.5,1.5,4,330,80,0,1",
                "Style: Liyuu,Lato ExtraBold,70,&H00FFFFFF,&H000000FF,&H00E0A300,&H00000000,-1,0,0,0,100,100,0,0,1,2.5,1.5,4,330,80,0,1",
                "",
                "[Events]",
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
                # Second line was retagged by hand in Aegisub to Liyuu, but still
                # carries slot 1's position - the bug the feedback describes.
                r"Dialogue: 0,0:00:00.00,0:00:02.00,Date Sayuri,,0,0,0,,{\pos(330,180)}Sayuri speaking",
                r"Dialogue: 0,0:00:02.00,0:00:04.00,Liyuu,,0,0,0,,{\pos(330,180)}Actually Liyuu",
            ]
        ),
        encoding="utf-8",
    )


def test_relayout_strips_pos_and_rebuilds_slot_styles(tmp_path):
    import pyass

    ass_path = tmp_path / "episode.ass"
    map_path = tmp_path / "speaker_map.toml"
    _write_legacy_pos_ass(ass_path)
    _write_slot_speaker_map(map_path)

    result = runner.invoke(
        app, ["relayout", str(ass_path), "--speaker-map", str(map_path)]
    )
    assert result.exit_code == 0, result.output

    with open(ass_path, "r", encoding="utf-8") as handle:
        script = pyass.load(handle)

    # The hand-made speaker correction survives, and now actually moves the line.
    assert [event.style for event in script.events] == ["Date Sayuri", "Liyuu"]
    assert all(r"\pos(" not in event.text for event in script.events)
    assert [event.text for event in script.events] == [
        "Sayuri speaking",
        "Actually Liyuu",
    ]

    styles = {style.name: style for style in script.styles}
    assert styles["Date Sayuri"].alignment == pyass.Alignment.TOP_LEFT
    assert styles["Date Sayuri"].marginV < styles["Liyuu"].marginV


def test_relayout_leaves_styles_outside_the_speaker_map_alone(tmp_path):
    import pyass

    ass_path = tmp_path / "episode.ass"
    map_path = tmp_path / "speaker_map.toml"
    _write_minimal_ass(ass_path)
    _write_slot_speaker_map(map_path)

    result = runner.invoke(
        app, ["relayout", str(ass_path), "--speaker-map", str(map_path)]
    )
    assert result.exit_code == 0, result.output

    with open(ass_path, "r", encoding="utf-8") as handle:
        script = pyass.load(handle)

    assert "Default" in {style.name for style in script.styles}
    assert script.events[0].style == "Default"


def test_relayout_rejects_an_empty_speaker_map(tmp_path):
    ass_path = tmp_path / "episode.ass"
    map_path = tmp_path / "speaker_map.toml"
    _write_minimal_ass(ass_path)
    map_path.write_text("", encoding="utf-8")

    result = runner.invoke(
        app, ["relayout", str(ass_path), "--speaker-map", str(map_path)]
    )
    assert result.exit_code == 1


def test_relayout_slots_a_speaker_map_that_omits_slot_numbers(tmp_path):
    """load_speaker_map numbers slots in order when the TOML leaves them out."""
    import pyass

    ass_path = tmp_path / "episode.ass"
    map_path = tmp_path / "speaker_map.toml"
    _write_legacy_pos_ass(ass_path)
    map_path.write_text(
        '[speakers."0"]\nname = "Date Sayuri"\n\n[speakers."1"]\nname = "Liyuu"\n',
        encoding="utf-8",
    )

    result = runner.invoke(
        app, ["relayout", str(ass_path), "--speaker-map", str(map_path)]
    )
    assert result.exit_code == 0, result.output

    with open(ass_path, "r", encoding="utf-8") as handle:
        script = pyass.load(handle)
    styles = {style.name: style for style in script.styles}
    assert styles["Date Sayuri"].marginV < styles["Liyuu"].marginV


def test_assign_speakers_writes_positioned_slot_styles(tmp_path):
    """Reassigning a speaker must move the line, not just recolour it."""
    import pyass

    ass_path = tmp_path / "episode.ass"
    map_path = tmp_path / "speaker_map.toml"
    _write_legacy_pos_ass(ass_path)
    _write_slot_speaker_map(map_path)

    # Assign both raw styles to speaker 2 (Liyuu), i.e. slot 2.
    result = runner.invoke(
        app,
        ["assign-speakers", str(ass_path), "--speaker-map", str(map_path)],
        input="2\n2\n",
    )
    assert result.exit_code == 0, result.output

    with open(ass_path, "r", encoding="utf-8") as handle:
        script = pyass.load(handle)

    assert {event.style for event in script.events} == {"Liyuu"}
    assert all(r"\pos(" not in event.text for event in script.events)

    liyuu = next(style for style in script.styles if style.name == "Liyuu")
    assert liyuu.alignment == pyass.Alignment.TOP_LEFT
    # Slot 2 of 2 on a 1080 canvas: the lower band, not the old bottom-centred
    # Arial this command used to write.
    assert liyuu.marginV > 540
    assert liyuu.fontName == "Lato ExtraBold"


def test_run_exits_when_profile_missing(tmp_path, monkeypatch, caplog):
    video_path = tmp_path / "video.mp4"
    video_path.write_text("fake", encoding="utf-8")

    def _raise_missing(profile):
        raise FileNotFoundError(f"Profile {profile}.toml not found in profiles/local.")

    monkeypatch.setattr(cli_module, "load_unified_profile", _raise_missing)

    with caplog.at_level(logging.ERROR, logger="autosub.cli"):
        result = runner.invoke(
            app, ["run", str(video_path), "--profile", "proseka/mmj"]
        )

    assert result.exit_code == 1
    assert "proseka/mmj.toml not found" in caplog.text


def test_format_exits_when_profile_normalizer_config_invalid(
    tmp_path, monkeypatch, caplog
):
    transcript_path = tmp_path / "transcript.json"
    transcript_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        cli_module,
        "load_unified_profile",
        lambda _profile: {"format": {"normalizer": {"engine": "bogus"}}},
    )

    with caplog.at_level(logging.ERROR, logger="autosub.cli"):
        result = runner.invoke(
            app, ["format", str(transcript_path), "--profile", "broken"]
        )

    assert result.exit_code == 1
    assert "Unsupported format.normalizer.engine" in caplog.text


def test_run_consolidates_artifacts_by_default(tmp_path, monkeypatch):
    video_path = tmp_path / "video.mp4"
    video_path.write_text("fake", encoding="utf-8")
    out_dir = tmp_path / "output"
    out_dir.mkdir()

    format_kwargs: dict[str, object] = {}
    translate_kwargs: dict[str, object] = {}
    postprocess_kwargs: dict[str, object] = {}
    logged_files: list[Path] = []

    monkeypatch.setattr(
        cli_module, "_add_file_logger", lambda path: logged_files.append(path)
    )
    monkeypatch.setattr(
        cli_module.transcribe_main, "transcribe", lambda *args, **kwargs: None
    )

    def fake_format(*args, **kwargs):
        format_kwargs.update(kwargs)
        out_json = kwargs["output_json_path"]
        out_json.write_text("{}", encoding="utf-8")

    def fake_translate(*args, **kwargs):
        translate_kwargs.update(kwargs)
        args[1].write_text("{}", encoding="utf-8")
        kwargs["output_ass_path"].write_text("[Events]\n", encoding="utf-8")

    def fake_postprocess(*args, **kwargs):
        postprocess_kwargs.update(kwargs)

    monkeypatch.setattr(cli_module.format_module, "format_subtitles", fake_format)
    monkeypatch.setattr(
        cli_module.translate_module, "translate_subtitles", fake_translate
    )
    monkeypatch.setattr(
        cli_module.postprocess_module, "postprocess_subtitles", fake_postprocess
    )

    result = runner.invoke(
        app,
        [
            "run",
            str(video_path),
            "--out-dir",
            str(out_dir),
            "--save-log",
            "--no-extract-keyframes",
        ],
    )

    assert result.exit_code == 0
    expected_log_dir = out_dir / "video_logs"
    assert logged_files == [expected_log_dir / "run.log"]

    # Format step: routes formatted JSON and logs into video_logs/
    assert format_kwargs["log_dir"] == expected_log_dir
    assert format_kwargs["enable_trace"] is True
    assert (
        format_kwargs["output_json_path"] == expected_log_dir / "video_formatted.json"
    )

    # Translate step: routes traces and chunk logs into video_logs/
    assert translate_kwargs["log_dir"] == expected_log_dir
    assert translate_kwargs["enable_trace"] is True
    assert translate_kwargs["output_ass_path"] == out_dir / "video_translated.ass"

    # Postprocess step: overwrites translated JSON and ASS in-place
    assert postprocess_kwargs["output_json_path"] == out_dir / "video_translated.json"
    assert postprocess_kwargs["output_ass_path"] == out_dir / "video_translated.ass"

    # Root out_dir should be clean: no _formatted.json, _postprocessed.json, or _final.ass
    assert (out_dir / "video_translated.json").exists()
    assert (out_dir / "video_translated.ass").exists()
    assert not (out_dir / "video_formatted.json").exists()
    assert not (out_dir / "video_postprocessed.json").exists()
    assert not (out_dir / "video_final.ass").exists()
    assert not (out_dir / "video.llm_trace.jsonl").exists()
    assert not (out_dir / "video.edit_audit.tsv").exists()


def test_translate_save_log_uses_deterministic_folder(tmp_path, monkeypatch):
    input_json = tmp_path / "my_video_formatted.json"
    input_json.write_text("{}", encoding="utf-8")
    translate_kwargs: dict[str, object] = {}
    logged_files: list[Path] = []

    monkeypatch.setattr(
        cli_module, "_add_file_logger", lambda path: logged_files.append(path)
    )

    def fake_translate(*args, **kwargs):
        translate_kwargs.update(kwargs)

    monkeypatch.setattr(
        cli_module.translate_module, "translate_subtitles", fake_translate
    )

    result = runner.invoke(app, ["translate", str(input_json), "--save-log"])

    assert result.exit_code == 0
    expected_log_dir = tmp_path / "my_video_logs"
    assert translate_kwargs["log_dir"] == expected_log_dir
    assert translate_kwargs["enable_trace"] is True
    assert logged_files == [expected_log_dir / "run.log"]
