import copy
import json
import typer
import logging
import tomllib
from pathlib import Path
from typing import Sequence

from click.core import ParameterSource

from autosub.core.cli_config import (
    CLIConfigError,
    apply_command_config,
    apply_run_config,
    load_cli_config,
)
from autosub.core.llm import LLMResolutionError, ReasoningEffort, resolve_llm_selection
from autosub.core.utils import parse_timestamp
from autosub.pipeline.transcribe import main as transcribe_main
from autosub.pipeline.format import main as format_module
from autosub.pipeline.postprocess import main as postprocess_module
from autosub.pipeline.translate import main as translate_module
from autosub.core.profile import load_unified_profile

LOG_FORMAT = "%(asctime)s:%(levelname)s:%(name)s: %(message)s"

logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

# The profile loader only raises FileNotFoundError (missing profile/prompt) or
# TOMLDecodeError (unparseable). Catching bare ValueError too would mask
# unrelated programming errors as a clean "profile load failed" exit.
PROFILE_LOAD_ERRORS = (FileNotFoundError, tomllib.TOMLDecodeError)
# format and run also call _extract_format_profile_config, which raises ValueError
# for invalid [format.normalizer] configuration.
FORMAT_PROFILE_LOAD_ERRORS = (FileNotFoundError, tomllib.TOMLDecodeError, ValueError)

app = typer.Typer(help="AutoSub CLI for Japanese subtitle generation and translation")


def _add_file_logger(log_path: Path) -> None:
    """Add a FileHandler to the root logger so all output is also saved to disk."""
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # allow DEBUG through to file handler
    # Keep console at INFO
    for h in root.handlers:
        h.setLevel(logging.INFO)
    handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    root.addHandler(handler)
    logger.info(f"Saving log to {log_path}")


@app.callback()
def main(
    ctx: typer.Context,
    config_path: Path = typer.Option(
        Path("config.toml"),
        "--config",
        dir_okay=False,
        help="Load CLI defaults from this TOML file. Defaults to ./config.toml when present.",
    ),
    no_config: bool = typer.Option(
        False,
        "--no-config",
        help="Ignore config.toml defaults for this invocation.",
    ),
):
    ctx.ensure_object(dict)

    if no_config:
        ctx.obj["cli_config"] = {}
        return

    if config_path.exists():
        try:
            ctx.obj["cli_config"] = load_cli_config(config_path)
        except CLIConfigError as exc:
            raise typer.BadParameter(str(exc), param_hint="--config") from exc
        return

    if ctx.get_parameter_source("config_path") != ParameterSource.DEFAULT:
        raise typer.BadParameter(
            f"Config file not found: {config_path}", param_hint="--config"
        )

    ctx.obj["cli_config"] = {}


def _command_option_has_config_override(
    ctx: typer.Context, command_name: str, parameter_name: str
) -> bool:
    cli_config = (ctx.obj or {}).get("cli_config", {})
    return parameter_name in cli_config.get(command_name, {})


def _run_option_has_config_override(ctx: typer.Context, parameter_name: str) -> bool:
    cli_config = (ctx.obj or {}).get("cli_config", {})
    return parameter_name in cli_config.get(
        "run", {}
    ) or parameter_name in cli_config.get("translate", {})


def _resolve_model_selection_or_exit(
    *,
    model: str,
    provider: str | None,
) -> tuple[str, str]:
    try:
        selection = resolve_llm_selection(model=model, provider=provider)
    except LLMResolutionError as exc:
        raise typer.BadParameter(str(exc), param_hint="--model") from exc
    return selection.provider, selection.model or model


def _exception_summary(exc: BaseException) -> str:
    message = str(exc).strip()
    if not message:
        return type(exc).__name__
    return f"{type(exc).__name__}: {message}"


def _extract_format_profile_config(profile_data: dict) -> tuple[dict, dict, dict]:
    format_profile = profile_data.get("format", {})
    timing_config = {
        key: value
        for key, value in format_profile.items()
        if key not in {"extensions", "replacements", "normalizer"}
    }
    replacements = format_profile.get("replacements", {})
    normalizer_config = format_profile.get("normalizer", {})
    if normalizer_config:
        normalizer_config = copy.deepcopy(normalizer_config)
        engine = str(normalizer_config.get("engine", "exact")).lower()
        normalizer_config["engine"] = engine
        if engine == "exact":
            normalizer_config.setdefault("replacements", copy.deepcopy(replacements))
        elif engine == "llm":
            if replacements:
                raise ValueError(
                    '[format.replacements] cannot be combined with [format.normalizer] engine="llm".'
                )
        else:
            raise ValueError(
                f"Unsupported format.normalizer.engine '{engine}'. Expected 'exact' or 'llm'."
            )
    elif replacements:
        normalizer_config = {
            "engine": "exact",
            "replacements": copy.deepcopy(replacements),
        }
    return (
        timing_config,
        format_profile.get("extensions", {}),
        normalizer_config,
    )


def _build_glossary_prompt(glossary: dict[str, str]) -> str | None:
    if not glossary:
        return None

    glossary_text = "Glossary (Always translate these exact phrases):\n"
    for source_text, translated_text in glossary.items():
        glossary_text += f'- "{source_text}" -> "{translated_text}"\n'
    return glossary_text


def _coerce_time_values(
    value: str | Sequence[str] | None,
) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _validate_time_range(
    start_time: str | None, end_time: str | None, range_number: int | None = None
) -> None:
    label_prefix = f"Range {range_number}: " if range_number is not None else ""
    try:
        start_seconds = parse_timestamp(start_time) if start_time is not None else None
        end_seconds = parse_timestamp(end_time) if end_time is not None else None
    except ValueError as exc:
        raise typer.BadParameter(
            f"{label_prefix}{exc}", param_hint="--start/--end"
        ) from exc

    if (
        start_seconds is not None
        and end_seconds is not None
        and end_seconds <= start_seconds
    ):
        raise typer.BadParameter(
            f"{label_prefix}end time must be greater than start time.",
            param_hint="--start/--end",
        )


def _normalize_time_ranges(
    start: str | Sequence[str] | None, end: str | Sequence[str] | None
) -> list[tuple[str | None, str | None]]:
    starts = _coerce_time_values(start)
    ends = _coerce_time_values(end)

    if len(starts) <= 1 and len(ends) <= 1:
        start_time = starts[0] if starts else None
        end_time = ends[0] if ends else None
        _validate_time_range(start_time, end_time)
        return [(start_time, end_time)]

    if len(starts) != len(ends):
        raise typer.BadParameter(
            "When using repeated --start/--end flags, the number of starts and ends must match.",
            param_hint="--start/--end",
        )

    time_ranges: list[tuple[str | None, str | None]] = []
    for index, (start_time, end_time) in enumerate(zip(starts, ends), start=1):
        _validate_time_range(start_time, end_time, range_number=index)
        time_ranges.append((start_time, end_time))
    return time_ranges


def _transcript_hash(transcript_path: Path) -> str:
    """Compute a short hash of a transcript file for staleness detection."""
    import hashlib

    with open(transcript_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def _interactive_speaker_review(
    result,
    speaker_map: dict[str, dict],
    output_path: Path,
    sample_count: int = 3,
    transcript_path: Path | None = None,
) -> dict[str, dict] | None:
    """Run interactive speaker label review and write assignments.

    Returns the loaded assignments dict, or None if no assignments were made.
    """
    from autosub.core.speaker_map import load_speaker_map

    # Group words by speaker label
    speaker_words: dict[str, list] = {}
    for w in result.words:
        label = w.speaker or "unknown"
        if label not in speaker_words:
            speaker_words[label] = []
        speaker_words[label].append(w)

    # Deduplicate real speakers from the map
    real_speakers: list[dict] = []
    seen_names: set[str] = set()
    for entry in speaker_map.values():
        if entry["name"] not in seen_names:
            real_speakers.append(entry)
            seen_names.add(entry["name"])

    if not real_speakers:
        logger.error("Speaker map has no speaker entries.")
        return None

    # Display samples per label
    sorted_labels = sorted(speaker_words.keys(), key=lambda x: (not x.isdigit(), x))
    typer.echo("\n=== Speaker Labels in Transcript ===\n")

    for label in sorted_labels:
        words = speaker_words[label]
        if len(words) <= sample_count * 10:
            indices = [0]
        else:
            step = len(words) // sample_count
            indices = [i * step for i in range(sample_count)]

        typer.echo(f"Speaker {label} ({len(words)} words):")
        for idx in indices:
            snippet_words = words[idx : idx + 10]
            t = snippet_words[0].start_time
            mins = int(t // 60)
            secs = t % 60
            text = "".join(w.word for w in snippet_words)
            if len(text) > 50:
                text = text[:47] + "..."
            typer.echo(f"  [{mins:02d}:{secs:04.1f}] {text}")
        typer.echo()

    # Interactive mapping
    typer.echo("=== Known Speakers ===\n")
    for i, sp in enumerate(real_speakers, 1):
        char = f" ({sp['character']})" if sp.get("character") else ""
        typer.echo(f"  {i}. {sp['name']}{char}")
    typer.echo()

    assignments: dict[str, dict] = {}
    for label in sorted_labels:
        while True:
            choice = typer.prompt(
                f'Assign label "{label}" → [1-{len(real_speakers)}/skip]',
                default="skip",
            )
            if choice.lower() == "skip":
                break
            try:
                idx = int(choice)
                if 1 <= idx <= len(real_speakers):
                    assignments[label] = real_speakers[idx - 1]
                    typer.echo(f"  → {real_speakers[idx - 1]['name']}")
                    break
                else:
                    typer.echo(f"  Enter 1-{len(real_speakers)} or 'skip'")
            except ValueError:
                typer.echo(f"  Enter 1-{len(real_speakers)} or 'skip'")

    if not assignments:
        logger.info("No assignments made.")
        return None

    # Log summary
    skipped = [lbl for lbl in sorted_labels if lbl not in assignments]
    logger.info(
        f"Assigned {len(assignments)}/{len(sorted_labels)} labels, "
        f"skipped {len(skipped)}: {skipped if skipped else 'none'}"
    )
    for label, entry in sorted(assignments.items()):
        word_count = len(speaker_words[label])
        logger.info(f"  Label {label} ({word_count} words) → {entry['name']}")

    # Write assignments file
    lines = [
        "# Speaker assignments generated by review-speakers",
    ]
    if transcript_path:
        lines.append(f'transcript_hash = "{_transcript_hash(transcript_path)}"')
    lines.append("")
    for label, entry in sorted(assignments.items(), key=lambda x: x[0]):
        lines.append(f'[speakers."{label}"]')
        lines.append(f'name = "{entry["name"]}"')
        if entry.get("character"):
            lines.append(f'character = "{entry["character"]}"')
        if entry.get("color"):
            lines.append(f'color = "{entry["color"]}"')
        lines.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    logger.info(f"Wrote speaker assignments to {output_path}")
    return load_speaker_map(output_path)


@app.command()
def transcribe(
    ctx: typer.Context,
    video_path: Path = typer.Argument(
        ..., help="Path to the input video or audio file"
    ),
    output: Path = typer.Option(
        Path("transcript.json"),
        "--out",
        "-o",
        help="Path to save the output JSON transcript",
    ),
    language: str = typer.Option(
        "ja-JP",
        "--language",
        "-l",
        help="Language code for transcription (e.g. ja-JP, en-US)",
    ),
    vocab: list[str] = typer.Option(
        None,
        "--vocab",
        "-v",
        help="Custom context terminology to increase probability of recognition (can be passed multiple times).",
    ),
    profile: str = typer.Option(
        None,
        "--profile",
        help="Profile name to load transcription vocabulary hints.",
    ),
    transcription_backend: str = typer.Option(
        "chirp_3",
        "--backend",
        "--transcription-backend",
        help="Transcription backend to use ('chirp_2', 'chirp_3', 'whisperx', or 'gemini').",
    ),
    gemini_model: str = typer.Option(
        "gemini-4-carbon",
        "--gemini-model",
        help="Gemini model name when --backend gemini is selected.",
    ),
    speaker_map: Path = typer.Option(
        None,
        "--speaker-map",
        help="Optional speaker_map.toml providing speaker names/characters for Gemini diarization.",
        exists=True,
        dir_okay=False,
    ),
    whisper_model: str = typer.Option(
        "large-v2",
        "--whisper-model",
        help="WhisperX model name when --backend whisperx is selected.",
    ),
    whisper_device: str = typer.Option(
        "cpu",
        "--whisper-device",
        help="Device for WhisperX transcription ('cpu' or 'cuda').",
    ),
    whisper_compute_type: str = typer.Option(
        "int8",
        "--whisper-compute-type",
        help="CTranslate2 compute type for WhisperX (for example 'int8' or 'float16').",
    ),
    whisper_batch_size: int = typer.Option(
        16,
        "--whisper-batch-size",
        min=1,
        help="Batch size for WhisperX transcription.",
    ),
    whisper_diarize: bool = typer.Option(
        False,
        "--whisper-diarize/--no-whisper-diarize",
        help="Enable WhisperX diarization and populate speaker labels.",
    ),
    whisper_hf_token: str = typer.Option(
        None,
        "--whisper-hf-token",
        help="Optional Hugging Face token for WhisperX diarization.",
    ),
    speakers: int = typer.Option(
        None,
        "--speakers",
        "-s",
        help="Number of speakers for diarization. Enables per-word speaker labels in the transcript.",
    ),
    start: list[str] = typer.Option(
        None,
        "--start",
        help="Start time for transcription (e.g. 00:01:00 or 60). Can be passed multiple times and pairs by order with --end.",
    ),
    end: list[str] = typer.Option(
        None,
        "--end",
        help="End time for transcription (e.g. 00:04:00 or 240). Can be passed multiple times and pairs by order with --start.",
    ),
):
    """
    Extracts audio and transcribes speech with the selected backend.
    """
    resolved = apply_command_config(
        ctx,
        "transcribe",
        {
            "output": output,
            "language": language,
            "vocab": vocab,
            "profile": profile,
            "transcription_backend": transcription_backend,
            "whisper_model": whisper_model,
            "whisper_device": whisper_device,
            "whisper_compute_type": whisper_compute_type,
            "whisper_batch_size": whisper_batch_size,
            "whisper_diarize": whisper_diarize,
            "whisper_hf_token": whisper_hf_token,
            "gemini_model": gemini_model,
            "speaker_map": speaker_map,
            "start": start,
            "end": end,
        },
    )
    output = resolved["output"]
    language = resolved["language"]
    vocab = resolved["vocab"]
    profile = resolved["profile"]
    transcription_backend = resolved["transcription_backend"]
    whisper_model = resolved["whisper_model"]
    whisper_device = resolved["whisper_device"]
    whisper_compute_type = resolved["whisper_compute_type"]
    whisper_batch_size = resolved["whisper_batch_size"]
    whisper_diarize = resolved["whisper_diarize"]
    whisper_hf_token = resolved["whisper_hf_token"]
    gemini_model = resolved["gemini_model"]
    speaker_map = resolved["speaker_map"]
    start = resolved["start"]
    end = resolved["end"]
    time_ranges = _normalize_time_ranges(start, end)

    logger.info(f"Starting transcription pipeline for: {video_path}")

    loaded_speaker_map = None
    if speaker_map:
        from autosub.core.speaker_map import load_speaker_map

        loaded_speaker_map = load_speaker_map(speaker_map)

    final_vocab = []
    classify_roles = False
    profile_corners: list[dict] = []
    if profile:
        try:
            profile_data = load_unified_profile(profile)
        except PROFILE_LOAD_ERRORS as e:
            logger.error(f"Error while loading transcribe profile: {e}")
            raise typer.Exit(code=1)
        final_vocab.extend(profile_data.get("transcribe", {}).get("vocab", []))
        classify_roles = bool(
            profile_data.get("format", {})
            .get("extensions", {})
            .get("radio_discourse", {})
            .get("enabled", False)
        )
        profile_corners = list(profile_data.get("corners", []) or [])
    if vocab:
        # Explicit hints lead the profile's, so a vocab limit never drops them.
        final_vocab[:0] = vocab

    try:
        result = transcribe_main.transcribe(
            video_path,
            output,
            language,
            final_vocab,
            time_ranges=time_ranges,
            transcription_backend=transcription_backend,
            whisper_model=whisper_model,
            whisper_device=whisper_device,
            whisper_compute_type=whisper_compute_type,
            whisper_batch_size=whisper_batch_size,
            whisper_diarize=whisper_diarize,
            whisper_hf_token=whisper_hf_token,
            num_speakers=speakers,
            gemini_model=gemini_model,
            speaker_map=loaded_speaker_map,
            classify_roles=classify_roles,
            corners=profile_corners or None,
        )
        logger.info(
            f"Success! Saved {len(getattr(result, 'segments', []))} segments ({len(result.words)} words) to {output}"
        )
    except Exception as e:
        logger.exception("Error during transcription (%s)", _exception_summary(e))
        raise typer.Exit(code=1)


@app.command()
def format(
    ctx: typer.Context,
    input_transcripts: list[Path] = typer.Argument(
        ...,
        help="One or more input transcript.json files generated by the transcribe command.",
        exists=True,
        dir_okay=False,
    ),
    out: Path = typer.Option(
        None,
        "--out",
        help="Path to save the generated output .ass file (defaults to original.ass in the same directory).",
    ),
    json_out: Path = typer.Option(
        None,
        "--json-out",
        help="Path to save the formatted JSON passed to the translate stage.",
    ),
    keyframes: Path = typer.Option(
        None, "--keyframes", help="Path to Aegisub keyframes log for snapping."
    ),
    fps: float = typer.Option(
        0.0, "--fps", help="Video FPS, required if --keyframes is used."
    ),
    profile: str = typer.Option(
        None,
        "--profile",
        help="Profile name to load timing and formatting extension configuration.",
    ),
    speaker_map: Path = typer.Option(
        None,
        "--speaker-map",
        help="Path to speaker_map.toml mapping diarization labels to speaker names and colors.",
        exists=True,
        dir_okay=False,
    ),
):
    """
    Step 2: Converts a transcript JSON into timed single-lane .ass subtitles.
    """
    resolved = apply_command_config(
        ctx,
        "format",
        {
            "out": out,
            "json_out": json_out,
            "keyframes": keyframes,
            "fps": fps,
            "profile": profile,
        },
    )
    out = resolved["out"]
    json_out = resolved["json_out"]
    keyframes = resolved["keyframes"]
    fps = resolved["fps"]
    profile = resolved["profile"]

    if not out:
        out = input_transcripts[0].with_name("original.ass")
    if not json_out:
        json_out = out.with_name("formatted.json")

    if keyframes and fps <= 0:
        logger.error("--fps is required when --keyframes is provided.")
        raise typer.Exit(code=1)

    timing_config = {}
    extensions_config = {}
    normalizer_config = {}
    if profile:
        try:
            profile_data = load_unified_profile(profile)
            timing_config, extensions_config, normalizer_config = (
                _extract_format_profile_config(profile_data)
            )
        except FORMAT_PROFILE_LOAD_ERRORS as e:
            logger.error(f"Error while loading format profile: {e}")
            raise typer.Exit(code=1)

    loaded_speaker_map = None
    if speaker_map:
        from autosub.core.speaker_map import load_speaker_map

        loaded_speaker_map = load_speaker_map(speaker_map)

    kf_ms = None
    if keyframes and fps > 0:
        from autosub.pipeline.video.keyframes import parse_aegisub_keyframes

        kf_ms = parse_aegisub_keyframes(keyframes, fps)

    try:
        format_module.format_subtitles(
            input_transcripts,
            out,
            output_json_path=json_out,
            keyframes=kf_ms,
            timing_config=timing_config,
            extensions_config=extensions_config,
            normalizer_config=normalizer_config,
            speaker_map=loaded_speaker_map,
        )
    except Exception as e:
        logger.error(f"Error during formatting: {e}")
        raise typer.Exit(code=1)


@app.command()
def translate(
    ctx: typer.Context,
    input_json: Path = typer.Argument(
        ...,
        help="Path to the formatted JSON generated by the format command.",
        exists=True,
        dir_okay=False,
    ),
    out: Path = typer.Option(
        None,
        "--out",
        help="Path to save the translated JSON (defaults to translated.json in the same directory).",
    ),
    ass_out: Path = typer.Option(
        None,
        "--ass-out",
        help="Path to save the rendered translated .ass byproduct.",
    ),
    engine: str = typer.Option(
        "vertex",
        "--engine",
        "-e",
        help="Translation engine to use ('vertex' or 'cloud-v3').",
    ),
    prompt: str = typer.Option(
        None, "--prompt", "-p", help="System prompt to guide the LLM translation."
    ),
    profile: str = typer.Option(
        None,
        "--profile",
        help="Profile name to load translation prompt settings.",
    ),
    target_lang: str = typer.Option("en", "--target", help="Target language code."),
    source_lang: str = typer.Option("ja", "--source", help="Source language code."),
    vertex_model: str | None = typer.Option(
        None,
        "--model",
        "--llm-model",
        "--vertex-model",
        help="LLM model name for translation. Also infers the provider for Gemini, Claude, and OpenAI model names.",
    ),
    vertex_location: str = typer.Option(
        "global",
        "--llm-location",
        "--vertex-location",
        help="LLM location or region for translation.",
    ),
    llm_provider: str = typer.Option(
        "google-vertex",
        "--llm-provider",
        help="LLM provider to use for the vertex engine ('google-vertex', 'anthropic-vertex', 'anthropic', 'openai', 'openrouter', or 'claude-cli' for the local Claude Code CLI).",
    ),
    vertex_reasoning_effort: ReasoningEffort | None = typer.Option(
        "medium",
        "--llm-reasoning-effort",
        "--vertex-reasoning-effort",
        help="Provider-agnostic reasoning effort for LLM translation ('off', 'minimal', 'low', 'medium', or 'high').",
    ),
    vertex_reasoning_budget: int | None = typer.Option(
        None,
        "--llm-reasoning-budget",
        "--vertex-reasoning-budget",
        help="Optional token-budget override for LLM reasoning. For Gemini 2.5 this maps directly to thinking budget; for level-only models it is converted heuristically.",
    ),
    vertex_reasoning_dynamic: bool | None = typer.Option(
        None,
        "--llm-reasoning-dynamic/--no-llm-reasoning-dynamic",
        "--vertex-reasoning-dynamic/--no-vertex-reasoning-dynamic",
        help="Request dynamic reasoning budget when the selected provider and model family support it.",
    ),
    bilingual: bool = typer.Option(
        False,
        "--bilingual/--replace",
        help="Include original text on top, or replace completely.",
    ),
    chunk_size: int = typer.Option(
        0,
        "--chunk-size",
        min=0,
        help="Number of subtitle lines per chunk. Use 0 to disable chunking.",
    ),
    mark_chunks: bool = typer.Option(
        False,
        "--mark-chunks/--no-mark-chunks",
        help="Insert comment events at artificial chunk boundaries for review.",
    ),
    save_log: bool = typer.Option(
        False,
        "--save-log/--no-save-log",
        help="Save full log output to a .log file next to the output file.",
    ),
    retry_chunk: list[int] = typer.Option(
        None,
        "--retry-chunk",
        help="Re-translate specific chunk(s) by number (1-based). Can be passed multiple times.",
    ),
    speaker_map: Path = typer.Option(
        None,
        "--speaker-map",
        help="Path to speaker_map.toml to inject speaker identity context into the translation prompt.",
        exists=True,
        dir_okay=False,
    ),
    reflow: bool = typer.Option(
        True,
        "--reflow/--no-reflow",
        help="Re-split translated lines at natural English boundaries (moves dangling connectives to the next line).",
    ),
    reflow_engine: str = typer.Option(
        "deterministic",
        "--reflow-engine",
        help="Reflow re-split engine: 'deterministic' (no API calls) or 'llm' (cheap flash-lite model chooses break points).",
    ),
    reflow_model: str = typer.Option(
        None,
        "--reflow-model",
        help="Model for the 'llm' reflow engine (defaults to flash-lite; override if your project lacks access to it).",
    ),
):
    """
    Step 3: Translates formatted JSON using the configured Translation Engine.
    """
    resolved = apply_command_config(
        ctx,
        "translate",
        {
            "out": out,
            "ass_out": ass_out,
            "engine": engine,
            "prompt": prompt,
            "profile": profile,
            "target_lang": target_lang,
            "source_lang": source_lang,
            "vertex_model": vertex_model,
            "vertex_location": vertex_location,
            "llm_provider": llm_provider,
            "vertex_reasoning_effort": vertex_reasoning_effort,
            "vertex_reasoning_budget": vertex_reasoning_budget,
            "vertex_reasoning_dynamic": vertex_reasoning_dynamic,
            "bilingual": bilingual,
            "chunk_size": chunk_size,
            "reflow": reflow,
            "reflow_engine": reflow_engine,
            "reflow_model": reflow_model,
        },
    )
    out = resolved["out"]
    ass_out = resolved["ass_out"]
    engine = resolved["engine"]
    prompt = resolved["prompt"]
    profile = resolved["profile"]
    target_lang = resolved["target_lang"]
    source_lang = resolved["source_lang"]
    vertex_model = resolved["vertex_model"]
    vertex_location = resolved["vertex_location"]
    llm_provider = resolved["llm_provider"]
    vertex_reasoning_effort = resolved["vertex_reasoning_effort"]
    vertex_reasoning_budget = resolved["vertex_reasoning_budget"]
    vertex_reasoning_dynamic = resolved["vertex_reasoning_dynamic"]
    bilingual = resolved["bilingual"]
    chunk_size = resolved["chunk_size"]
    reflow = resolved["reflow"]
    reflow_engine = resolved["reflow_engine"]
    reflow_model = resolved["reflow_model"]

    if not out:
        out = input_json.with_name("translated.json")
    if not ass_out:
        ass_out = out.with_suffix(".ass")

    translate_log_dir = None
    if save_log:
        log_stem = input_json.stem.removesuffix("_formatted")
        translate_log_dir = input_json.parent / f"{log_stem}_logs"
        translate_log_dir.mkdir(parents=True, exist_ok=True)
        _add_file_logger(translate_log_dir / "run.log")

    loaded_speaker_map = None
    if speaker_map:
        from autosub.core.speaker_map import load_speaker_map

        loaded_speaker_map = load_speaker_map(speaker_map)

    final_prompt_parts = []
    min_duration_ms = 500
    if profile:
        try:
            profile_data = load_unified_profile(profile)
        except PROFILE_LOAD_ERRORS as e:
            logger.error(f"Error while loading translate profile: {e}")
            raise typer.Exit(code=1)
        format_cfg = profile_data.get("format", {})
        min_duration_ms = format_cfg.get(
            "min_duration_ms",
            format_cfg.get("timing", {}).get("min_duration_ms", 500),
        )
        translate_profile = profile_data.get("translate", {})
        final_prompt_parts.extend(translate_profile.get("prompt", []))
        glossary_text = _build_glossary_prompt(translate_profile.get("glossary", {}))
        if glossary_text:
            final_prompt_parts.append(glossary_text)

    if prompt:
        final_prompt_parts.append(prompt)

    if loaded_speaker_map:
        from autosub.core.speaker_map import build_speaker_prompt

        final_prompt_parts.append(build_speaker_prompt(loaded_speaker_map))

    final_prompt = "\n\n".join(final_prompt_parts) if final_prompt_parts else None

    resolved_engine = engine
    resolved_provider = llm_provider
    resolved_model = vertex_model
    provider_override = None
    if ctx.get_parameter_source(
        "llm_provider"
    ) != ParameterSource.DEFAULT or _command_option_has_config_override(
        ctx, "translate", "llm_provider"
    ):
        provider_override = llm_provider
    if vertex_model:
        if engine == "cloud-v3":
            raise typer.BadParameter(
                "--model cannot be used with --engine cloud-v3.",
                param_hint="--model",
            )
        resolved_engine = "vertex"
        resolved_provider, resolved_model = _resolve_model_selection_or_exit(
            model=vertex_model,
            provider=provider_override,
        )

    try:
        translate_module.translate_subtitles(
            input_json,
            out,
            output_ass_path=ass_out,
            engine=resolved_engine,
            system_prompt=final_prompt,
            target_lang=target_lang,
            source_lang=source_lang,
            bilingual=bilingual,
            model=resolved_model,
            location=vertex_location,
            provider=resolved_provider,
            reasoning_effort=vertex_reasoning_effort,
            reasoning_budget_tokens=vertex_reasoning_budget,
            reasoning_dynamic=vertex_reasoning_dynamic,
            chunk_size=chunk_size,
            debug=mark_chunks,
            retry_chunks=retry_chunk or None,
            log_dir=translate_log_dir,
            reflow=reflow,
            reflow_engine=reflow_engine,
            reflow_model=reflow_model,
            speaker_map=loaded_speaker_map,
            min_duration_ms=min_duration_ms,
            enable_trace=bool(save_log),
        )
    except Exception as e:
        logger.error(f"Error during translation: {e}")
        raise typer.Exit(code=1)


@app.command()
def postprocess(
    ctx: typer.Context,
    input_json: Path = typer.Argument(
        ...,
        help="Path to the translated JSON generated by the translate command.",
        exists=True,
        dir_okay=False,
    ),
    out: Path = typer.Option(
        None,
        "--out",
        help="Path to save the postprocessed JSON (defaults to postprocessed.json in the same directory).",
    ),
    ass_out: Path = typer.Option(
        None,
        "--ass-out",
        help="Path to save the rendered final .ass byproduct.",
    ),
    profile: str = typer.Option(
        None,
        "--profile",
        help="Profile name to load postprocessing extension configuration.",
    ),
    bilingual: bool = typer.Option(
        False,
        "--bilingual/--replace",
        help="Treat the input as bilingual stacked subtitles, or translated-only subtitles.",
    ),
    speaker_map: Path = typer.Option(
        None,
        "--speaker-map",
        help="Path to speaker_map.toml mapping API speaker labels to character names and colors.",
    ),
):
    """
    Step 4: Applies optional post-translation subtitle cleanup and editorial transforms.
    """
    resolved = apply_command_config(
        ctx,
        "postprocess",
        {
            "out": out,
            "ass_out": ass_out,
            "profile": profile,
            "bilingual": bilingual,
        },
    )
    out = resolved["out"]
    ass_out = resolved["ass_out"]
    profile = resolved["profile"]
    bilingual = resolved["bilingual"]

    loaded_speaker_map = None
    if speaker_map:
        from autosub.core.speaker_map import load_speaker_map

        loaded_speaker_map = load_speaker_map(speaker_map)

    if not out:
        out = input_json.with_name("postprocessed.json")
    if not ass_out:
        ass_out = out.with_suffix(".ass")

    final_extensions = {}
    min_duration_ms = 500
    if profile:
        try:
            profile_data = load_unified_profile(profile)
        except PROFILE_LOAD_ERRORS as e:
            logger.error(f"Error while loading postprocess profile: {e}")
            raise typer.Exit(code=1)
        final_extensions = profile_data.get("postprocess", {}).get("extensions", {})
        format_cfg = profile_data.get("format", {})
        min_duration_ms = format_cfg.get(
            "min_duration_ms",
            format_cfg.get("timing", {}).get("min_duration_ms", 500),
        )

    try:
        postprocess_module.postprocess_subtitles(
            input_json,
            output_json_path=out,
            output_ass_path=ass_out,
            extensions_config=final_extensions,
            bilingual=bilingual,
            speaker_map=loaded_speaker_map,
            min_duration_ms=min_duration_ms,
        )
    except Exception as e:
        logger.error(f"Error during postprocessing: {e}")
        raise typer.Exit(code=1)


@app.command(name="generate-overlay")
def generate_overlay(
    speaker_map_path: Path = typer.Option(
        ...,
        "--speaker-map",
        "-s",
        help="Path to speaker_map.toml defining speaker slots, colors, and avatars.",
        exists=True,
        dir_okay=False,
    ),
    output: Path = typer.Option(
        Path("radio_overlay.png"),
        "--output",
        "-o",
        help="Output filepath for the generated 1920x1080 transparent overlay PNG.",
    ),
    width: int = typer.Option(1920, "--width", help="Canvas width in pixels."),
    height: int = typer.Option(1080, "--height", help="Canvas height in pixels."),
):
    """
    Generate a 1920x1080 transparent PNG background overlay featuring avatar cards
    for radio subtitling based on a speaker map TOML configuration.
    """
    from autosub.tools.overlay_generator import generate_radio_overlay_image

    try:
        out_path = generate_radio_overlay_image(
            speaker_map_or_path=speaker_map_path,
            output_path=output,
            canvas_size=(width, height),
        )
        typer.echo(f"Successfully generated radio overlay image: {out_path}")
    except Exception as e:
        logger.error(f"Failed to generate overlay image: {e}")
        raise typer.Exit(code=1)


@app.command()
def report(
    ctx: typer.Context,
    original_ass: Path = typer.Argument(
        ...,
        help="Path to the original Japanese .ass file.",
        exists=True,
        dir_okay=False,
    ),
    translated_ass: Path = typer.Argument(
        ...,
        help="Path to the translated English .ass file.",
        exists=True,
        dir_okay=False,
    ),
    out: Path = typer.Option(
        None,
        "--out",
        "-o",
        help="Path to save the HTML report (defaults to report.html in the same directory).",
    ),
    video: Path = typer.Option(
        None,
        "--video",
        "-v",
        help="Path to the video file for the embedded player.",
    ),
    title: str = typer.Option(
        None,
        "--title",
        "-t",
        help="Report title (defaults to the original .ass filename stem).",
    ),
):
    """
    Generate a self-contained HTML review report comparing original and translated subtitles.

    Shows Japanese and English side-by-side with an embedded video player,
    click-to-seek, auto-highlighting of the current line, and issue detection filters.
    """
    from autosub.pipeline.report import main as report_module

    resolved = apply_command_config(
        ctx,
        "report",
        {
            "out": out,
            "video": video,
            "title": title,
        },
    )
    out = resolved["out"]
    video = resolved["video"]
    title = resolved["title"]

    if not out:
        out = original_ass.with_name("report.html")

    try:
        report_module.generate_report(
            original_ass,
            translated_ass,
            out,
            video_path=video,
            title=title,
        )
    except Exception as e:
        logger.error(f"Error generating report: {e}")
        raise typer.Exit(code=1)


@app.command(name="relayout")
def relayout(
    ass_file: Path = typer.Argument(
        ...,
        help="Path to the .ass subtitle file to re-lay out, updated in place.",
        exists=True,
        dir_okay=False,
    ),
    speaker_map_path: Path = typer.Option(
        ...,
        "--speaker-map",
        "-s",
        help="Path to speaker_map.toml defining speaker slots, colors, and avatars.",
        exists=True,
        dir_okay=False,
    ),
):
    """
    Rebuild the slot styles in a .ass file and drop any baked-in \\pos overrides.

    Older renders wrote each line's slot position into the event text. That
    position came from the cue's speaker rather than the Style the event
    references, so retagging a speaker in Aegisub recoloured the line but left it
    in the previous speaker's box. Position now lives in the style's margins.

    Run this once over an episode produced before that change. Each event keeps
    the Style it is already assigned to, so any speaker corrections made by hand
    survive.
    """
    import pyass

    from autosub.core.speaker_map import load_speaker_map, slot_styles_for_map
    from autosub.pipeline.format.generator import strip_pos_tags

    speaker_map = load_speaker_map(speaker_map_path)
    positioned = slot_styles_for_map(speaker_map)
    if not positioned:
        # load_speaker_map numbers slots for you, so this only happens when the
        # map has no speakers in it at all.
        logger.error("Speaker map defines no speakers, so there is no layout to apply.")
        raise typer.Exit(code=1)

    with open(ass_file, "r", encoding="utf-8") as handle:
        script = pyass.load(handle)

    used_styles = {event.style for event in script.events}
    unknown = sorted(used_styles - set(positioned))
    if unknown:
        logger.warning(
            "Leaving %d style(s) untouched, absent from the speaker map: %s",
            len(unknown),
            ", ".join(unknown),
        )

    script.styles = [
        style for style in script.styles if style.name not in positioned
    ] + list(positioned.values())

    dropped = strip_pos_tags(script)

    with open(ass_file, "w", encoding="utf-8") as handle:
        pyass.dump(script, handle)

    logger.info(
        "Re-laid out %s: %d slot style(s) rebuilt, %d \\pos override(s) removed.",
        ass_file,
        len(positioned),
        dropped,
    )


@app.command(name="assign-speakers")
def assign_speakers(
    ass_file: Path = typer.Argument(
        ...,
        help="Path to the .ass subtitle file to update.",
        exists=True,
        dir_okay=False,
    ),
    speaker_map_path: Path = typer.Option(
        ...,
        "--speaker-map",
        help="Path to speaker_map.toml with the real speaker identities.",
        exists=True,
        dir_okay=False,
    ),
    sample_lines: int = typer.Option(
        5,
        "--sample-lines",
        help="Number of sample lines to show per speaker label.",
    ),
):
    """
    Assign diarized speaker labels to real speakers in a .ass subtitle file.

    Parses the .ass file, groups events by style (raw diarization labels),
    shows sample lines for each label, and prompts you to assign each label
    to a speaker from the speaker map. Rewrites the .ass file in-place with
    updated style names and colors.

    Run this after reviewing the subtitle file in Aegisub where you can hear
    who is speaking.
    """
    import pyass

    from autosub.core.speaker_map import load_speaker_map, hex_to_pyass_color

    speaker_map = load_speaker_map(speaker_map_path)

    # Parse the .ass file
    with open(ass_file, "r", encoding="utf-8") as f:
        script = pyass.load(f)

    # Group events by style name
    style_events: dict[str, list[pyass.Event]] = {}
    for event in script.events:
        style_name = event.style
        if style_name not in style_events:
            style_events[style_name] = []
        style_events[style_name].append(event)

    if not style_events:
        logger.error("No events found in .ass file.")
        raise typer.Exit(code=1)

    # Deduplicate real speakers from the map
    real_speakers: list[dict] = []
    seen_names: set[str] = set()
    for entry in speaker_map.values():
        if entry["name"] not in seen_names:
            real_speakers.append(entry)
            seen_names.add(entry["name"])

    if not real_speakers:
        logger.error("Speaker map has no speaker entries.")
        raise typer.Exit(code=1)

    # Display samples per style/label
    sorted_labels = sorted(style_events.keys())
    typer.echo("\n=== Speaker Labels in Subtitle File ===\n")

    for label in sorted_labels:
        events = style_events[label]
        total_chars = sum(len(e.text) for e in events)

        # Time range
        first_time = min(e.start.total_seconds() for e in events)
        last_time = max(e.end.total_seconds() for e in events)
        first_mins, first_secs = int(first_time // 60), first_time % 60
        last_mins, last_secs = int(last_time // 60), last_time % 60

        typer.echo(
            f'Style "{label}" ({len(events)} lines, {total_chars} chars, '
            f"{first_mins:02d}:{first_secs:04.1f}-{last_mins:02d}:{last_secs:04.1f}):"
        )

        # Show evenly distributed samples
        count = min(sample_lines, len(events))
        if len(events) <= count:
            indices = list(range(len(events)))
        else:
            step = len(events) // count
            indices = [i * step for i in range(count)]

        for idx in indices:
            event = events[idx]
            t = event.start.total_seconds()
            mins = int(t // 60)
            secs = t % 60
            text = event.text
            if len(text) > 100:
                text = text[:97] + "..."
            typer.echo(f"  [{mins:02d}:{secs:04.1f}] {text}")
        typer.echo()

    # Interactive mapping
    typer.echo("=== Known Speakers ===\n")
    for i, sp in enumerate(real_speakers, 1):
        char = f" ({sp['character']})" if sp.get("character") else ""
        typer.echo(f"  {i}. {sp['name']}{char}")
    typer.echo()

    assignments: dict[str, dict] = {}
    for label in sorted_labels:
        while True:
            choice = typer.prompt(
                f'Assign style "{label}" → [1-{len(real_speakers)}/skip]',
                default="skip",
            )
            if choice.lower() == "skip":
                break
            try:
                idx = int(choice)
                if 1 <= idx <= len(real_speakers):
                    assignments[label] = real_speakers[idx - 1]
                    typer.echo(f"  → {real_speakers[idx - 1]['name']}")
                    break
                else:
                    typer.echo(f"  Enter 1-{len(real_speakers)} or 'skip'")
            except ValueError:
                typer.echo(f"  Enter 1-{len(real_speakers)} or 'skip'")

    if not assignments:
        logger.info("No assignments made.")
        raise typer.Exit()

    # Build new styles and remap events. Slot styles come from the shared builder
    # so a reassigned line lands in the right box as well as the right colour;
    # this command used to write its own flat bottom-centred style, which undid
    # the overlay layout for every line it touched.
    from autosub.core.speaker_map import slot_styles_for_map
    from autosub.pipeline.format.generator import strip_pos_tags

    positioned = slot_styles_for_map(speaker_map)

    new_styles: dict[str, pyass.Style] = {}
    for speaker_entry in assignments.values():
        name = speaker_entry["name"]
        if name in new_styles:
            continue
        if name in positioned:
            new_styles[name] = positioned[name]
            continue
        color = pyass.Color(r=255, g=255, b=255, a=0)  # default white
        if speaker_entry.get("color"):
            color = hex_to_pyass_color(speaker_entry["color"])
        new_styles[name] = pyass.Style(
            name=name,
            fontName="Arial",
            fontSize=48,
            isBold=True,
            primaryColor=color,
            outlineColor=pyass.Color(r=0, g=0, b=0, a=0),
            backColor=pyass.Color(r=0, g=0, b=0, a=0),
            outline=2.0,
            shadow=2.0,
            alignment=pyass.Alignment.BOTTOM,
            marginV=20,
        )

    # Keep styles for unassigned labels
    kept_styles = [s for s in script.styles if s.name not in assignments]
    script.styles = kept_styles + list(new_styles.values())

    # Remap event styles and names
    for event in script.events:
        if event.style in assignments:
            speaker_entry = assignments[event.style]
            event.style = speaker_entry["name"]
            event.name = speaker_entry["name"]

    # A \pos left over from an older render would pin the line to its previous
    # slot and quietly defeat the reassignment.
    dropped = strip_pos_tags(script)
    if dropped:
        logger.info("Removed %d stale \\pos override(s).", dropped)

    # Write back
    with open(ass_file, "w", encoding="utf-8") as f:
        pyass.dump(script, f)

    logger.info(f"Updated {ass_file} with speaker assignments.")
    for old_label, entry in sorted(assignments.items()):
        count = len(style_events[old_label])
        logger.info(f'  "{old_label}" ({count} lines) → {entry["name"]}')


@app.command()
def run(
    ctx: typer.Context,
    video_path: Path = typer.Argument(
        ..., help="Path to the input video or audio file"
    ),
    out_dir: Path = typer.Option(
        None,
        "--out-dir",
        help="Directory to save generated files. Defaults to the input video's directory.",
    ),
    language: str = typer.Option(
        "ja-JP", "--language", "-l", help="Language code for transcription (e.g. ja-JP)"
    ),
    profile: str = typer.Option(
        None,
        "--profile",
        help="Profile name to load vocabulary, timing, prompt, and extension settings.",
    ),
    vocab: list[str] = typer.Option(
        None, "--vocab", "-v", help="Custom transcription hints."
    ),
    transcription_backend: str = typer.Option(
        "chirp_2",
        "--backend",
        "--transcription-backend",
        help="Transcription backend to use ('chirp_2', 'chirp_3', 'whisperx', or 'gemini').",
    ),
    gemini_model: str = typer.Option(
        "gemini-4-carbon",
        "--gemini-model",
        help="Gemini model name when --backend gemini is selected.",
    ),
    whisper_model: str = typer.Option(
        "large-v2",
        "--whisper-model",
        help="WhisperX model name when --backend whisperx is selected.",
    ),
    whisper_device: str = typer.Option(
        "cpu",
        "--whisper-device",
        help="Device for WhisperX transcription ('cpu' or 'cuda').",
    ),
    whisper_compute_type: str = typer.Option(
        "int8",
        "--whisper-compute-type",
        help="CTranslate2 compute type for WhisperX (for example 'int8' or 'float16').",
    ),
    whisper_batch_size: int = typer.Option(
        16,
        "--whisper-batch-size",
        min=1,
        help="Batch size for WhisperX transcription.",
    ),
    whisper_diarize: bool = typer.Option(
        False,
        "--whisper-diarize/--no-whisper-diarize",
        help="Enable WhisperX diarization and populate speaker labels.",
    ),
    whisper_hf_token: str = typer.Option(
        None,
        "--whisper-hf-token",
        help="Optional Hugging Face token for WhisperX diarization.",
    ),
    prompt: str = typer.Option(
        None, "--prompt", "-p", help="System prompt to guide the LLM translation."
    ),
    speaker_map: Path = typer.Option(
        None,
        "--speaker-map",
        help="Path to speaker_map.toml mapping diarization labels to speaker names and colors.",
        exists=True,
        dir_okay=False,
    ),
    target_lang: str = typer.Option("en", "--target", help="Target language code."),
    source_lang: str = typer.Option("ja", "--source", help="Source language code."),
    model: str | None = typer.Option(
        None,
        "--model",
        help="LLM model name for translation. Also infers the provider for Gemini, Claude, and OpenAI model names.",
    ),
    vertex_reasoning_effort: ReasoningEffort | None = typer.Option(
        "medium",
        "--llm-reasoning-effort",
        "--vertex-reasoning-effort",
        help="Provider-agnostic reasoning effort for LLM translation ('off', 'minimal', 'low', 'medium', or 'high').",
    ),
    llm_provider: str = typer.Option(
        "google-vertex",
        "--llm-provider",
        help="LLM provider to use for translation ('google-vertex', 'anthropic-vertex', 'anthropic', 'openai', 'openrouter', or 'claude-cli' for the local Claude Code CLI).",
    ),
    bilingual: bool = typer.Option(
        False, "--bilingual/--replace", help="Include original text on top."
    ),
    speakers: int = typer.Option(
        None,
        "--speakers",
        "-s",
        help="Number of speakers for diarization. Enables per-word speaker labels and per-speaker styles.",
    ),
    keyframes: Path = typer.Option(
        None,
        "--keyframes",
        help="Path to existing keyframes log (overrides extraction).",
    ),
    extract_keyframes: bool = typer.Option(
        True,
        "--extract-keyframes/--no-extract-keyframes",
        help="Automatically extract keyframes when optional external tooling is installed.",
    ),
    start: list[str] = typer.Option(
        None,
        "--start",
        help="Start time for transcription (e.g. 00:01:00 or 60). Can be passed multiple times and pairs by order with --end.",
    ),
    end: list[str] = typer.Option(
        None,
        "--end",
        help="End time for transcription (e.g. 00:04:00 or 240). Can be passed multiple times and pairs by order with --start.",
    ),
    chunk_size: int = typer.Option(
        0,
        "--chunk-size",
        min=0,
        help="Number of subtitle lines per chunk. Use 0 to disable chunking.",
    ),
    mark_chunks: bool = typer.Option(
        False,
        "--mark-chunks/--no-mark-chunks",
        help="Insert comment events at artificial chunk boundaries for review.",
    ),
    save_log: bool = typer.Option(
        False,
        "--save-log/--no-save-log",
        help="Save full log output to a .log file in the output directory.",
    ),
    retry_chunk: list[int] = typer.Option(
        None,
        "--retry-chunk",
        help="Re-translate specific chunk(s) by number (1-based). Can be passed multiple times.",
    ),
    reflow: bool = typer.Option(
        True,
        "--reflow/--no-reflow",
        help="Re-split translated lines at natural English boundaries (moves dangling connectives to the next line).",
    ),
    reflow_engine: str = typer.Option(
        "deterministic",
        "--reflow-engine",
        help="Reflow re-split engine: 'deterministic' (no API calls) or 'llm' (cheap flash-lite model chooses break points).",
    ),
    reflow_model: str = typer.Option(
        None,
        "--reflow-model",
        help="Model for the 'llm' reflow engine (defaults to flash-lite; override if your project lacks access to it).",
    ),
):
    """
    Runs the end-to-end Japanese pipeline (Transcribe -> Format -> Translate -> Postprocess).
    """
    resolved = apply_run_config(
        ctx,
        {
            "out_dir": out_dir,
            "language": language,
            "profile": profile,
            "vocab": vocab,
            "transcription_backend": transcription_backend,
            "whisper_model": whisper_model,
            "whisper_device": whisper_device,
            "whisper_compute_type": whisper_compute_type,
            "whisper_batch_size": whisper_batch_size,
            "whisper_diarize": whisper_diarize,
            "whisper_hf_token": whisper_hf_token,
            "gemini_model": gemini_model,
            "prompt": prompt,
            "target_lang": target_lang,
            "source_lang": source_lang,
            "model": model,
            "vertex_reasoning_effort": vertex_reasoning_effort,
            "llm_provider": llm_provider,
            "bilingual": bilingual,
            "keyframes": keyframes,
            "extract_keyframes": extract_keyframes,
            "start": start,
            "end": end,
            "chunk_size": chunk_size,
            "reflow": reflow,
            "reflow_engine": reflow_engine,
            "reflow_model": reflow_model,
        },
    )
    out_dir = resolved["out_dir"]
    language = resolved["language"]
    profile = resolved["profile"]
    vocab = resolved["vocab"]
    transcription_backend = resolved["transcription_backend"]
    whisper_model = resolved["whisper_model"]
    whisper_device = resolved["whisper_device"]
    whisper_compute_type = resolved["whisper_compute_type"]
    whisper_batch_size = resolved["whisper_batch_size"]
    whisper_diarize = resolved["whisper_diarize"]
    whisper_hf_token = resolved["whisper_hf_token"]
    gemini_model = resolved["gemini_model"]
    prompt = resolved["prompt"]
    target_lang = resolved["target_lang"]
    source_lang = resolved["source_lang"]
    model = resolved["model"]
    vertex_reasoning_effort = resolved["vertex_reasoning_effort"]
    llm_provider = resolved["llm_provider"]
    bilingual = resolved["bilingual"]
    keyframes = resolved["keyframes"]
    extract_keyframes = resolved["extract_keyframes"]
    start = resolved["start"]
    end = resolved["end"]
    chunk_size = resolved["chunk_size"]
    reflow = resolved["reflow"]
    reflow_engine = resolved["reflow_engine"]
    reflow_model = resolved["reflow_model"]
    time_ranges = _normalize_time_ranges(start, end)

    logger.info(f"Starting full autosub pipeline for: {video_path}")

    if not out_dir:
        out_dir = video_path.parent

    out_dir.mkdir(parents=True, exist_ok=True)

    stem = video_path.stem

    translate_log_dir = None
    if save_log:
        translate_log_dir = out_dir / f"{stem}_logs"
        translate_log_dir.mkdir(parents=True, exist_ok=True)
        _add_file_logger(translate_log_dir / "run.log")

    transcript_out = out_dir / f"{stem}_transcript.json"
    original_ass_out = out_dir / f"{stem}_original.ass"
    translated_json_out = out_dir / f"{stem}_translated.json"
    translated_ass_out = out_dir / f"{stem}_translated.ass"

    if translate_log_dir:
        formatted_json_out = translate_log_dir / f"{stem}_formatted.json"
    else:
        import tempfile
        from uuid import uuid4

        formatted_json_out = (
            Path(tempfile.gettempdir()) / f"{stem}_{uuid4().hex[:8]}_formatted.json"
        )

    # Resolve Profile
    final_vocab = []
    final_prompt_parts = []
    final_timing = {}
    final_format_extensions = {}
    final_postprocess_extensions = {}
    normalizer_config = {}
    replacements = {}
    final_corner_cues = []
    if profile:
        try:
            profile_data = load_unified_profile(profile)
            transcribe_profile = profile_data.get("transcribe", {})
            translate_profile = profile_data.get("translate", {})
            postprocess_profile = profile_data.get("postprocess", {})
            final_vocab.extend(transcribe_profile.get("vocab", []))
            final_prompt_parts.extend(translate_profile.get("prompt", []))
            final_timing, final_format_extensions, normalizer_config = (
                _extract_format_profile_config(profile_data)
            )
            final_postprocess_extensions = postprocess_profile.get("extensions", {})
            if not speakers and profile_data.get("speakers"):
                speakers = profile_data["speakers"]
            glossary_text = _build_glossary_prompt(
                translate_profile.get("glossary", {})
            )
            if glossary_text:
                final_prompt_parts.append(glossary_text)

            if profile_data.get("corners"):
                for c in profile_data["corners"]:
                    final_corner_cues.extend(c.get("cues", []))
                corners_text = "Recurring corners/segments in this program:\n"
                for corner in profile_data["corners"]:
                    corners_text += f"- {corner['name']}: {corner['description']}\n"
                    if corner.get("cues"):
                        corners_text += (
                            f"  Common cue phrases: {', '.join(corner['cues'])}\n"
                        )
                corners_text += (
                    "\nWhen you detect a transition to a new corner/segment, "
                    "prepend [CORNER: <corner name>] to the FIRST translated line of that segment. "
                    "Only mark the transition once per segment, not every line. "
                    "Example: [CORNER: Card Illustrations] Let's take a look at the card illustrations.\n\n"
                    "IMPORTANT: Do NOT mark a corner just because a cue phrase appears in passing. "
                    "The host may mention a segment topic briefly (e.g. previewing what's coming up later) "
                    "without actually transitioning to that segment. Only mark a corner when the overall "
                    "topic genuinely changes and the conversation shifts to that segment's content. "
                    "Look at the surrounding context, not just a single line."
                )
                final_prompt_parts.append(corners_text)
        except FORMAT_PROFILE_LOAD_ERRORS as e:
            logger.error(f"Failed while loading profile settings: {e}")
            raise typer.Exit(code=1)

    if vocab:
        # Explicit hints lead the profile's, so a vocab limit never drops them.
        final_vocab[:0] = vocab

    # Loaded once and used twice: to style the .ass by speaker at format time,
    # and to tell the translator who is in the room.
    loaded_speaker_map = None
    if speaker_map:
        from autosub.core.speaker_map import build_speaker_prompt, load_speaker_map

        loaded_speaker_map = load_speaker_map(speaker_map)
        final_prompt_parts.append(build_speaker_prompt(loaded_speaker_map))

    if prompt:
        final_prompt_parts.append(prompt)

    # Load speaker map early so it can be used in both prompt and format steps
    loaded_speaker_map = None
    if speaker_map:
        from autosub.core.speaker_map import load_speaker_map, build_speaker_prompt

        loaded_speaker_map = load_speaker_map(speaker_map)
        final_prompt_parts.append(build_speaker_prompt(loaded_speaker_map))

    final_prompt = "\n\n".join(final_prompt_parts) if final_prompt_parts else None
    resolved_provider = llm_provider
    resolved_model = model
    provider_override = None
    if ctx.get_parameter_source(
        "llm_provider"
    ) != ParameterSource.DEFAULT or _run_option_has_config_override(
        ctx, "llm_provider"
    ):
        provider_override = llm_provider
    if model:
        resolved_provider, resolved_model = _resolve_model_selection_or_exit(
            model=model,
            provider=provider_override,
        )

    # Step 1: Transcribe
    try:
        logger.info("[Step 1/4] Transcribing...")
        classify_roles = bool(
            final_format_extensions.get("radio_discourse", {}).get("enabled", False)
        )
        profile_corners = list(
            final_format_extensions.get("corners", {}).get("segments", []) or []
        )
        result = transcribe_main.transcribe(
            video_path,
            transcript_out,
            language,
            final_vocab,
            time_ranges=time_ranges,
            transcription_backend=transcription_backend,
            whisper_model=whisper_model,
            whisper_device=whisper_device,
            whisper_compute_type=whisper_compute_type,
            whisper_batch_size=whisper_batch_size,
            whisper_diarize=whisper_diarize,
            whisper_hf_token=whisper_hf_token,
            num_speakers=speakers,
            replacements=replacements or None,
            gemini_model=gemini_model,
            speaker_map=loaded_speaker_map,
            classify_roles=classify_roles,
            corners=profile_corners or None,
        )
    except Exception as e:
        logger.exception("Failed during transcription (%s)", _exception_summary(e))
        raise typer.Exit(code=1)

    # Log speaker label count for awareness (assignment deferred to assign-speakers)
    if speakers and result:
        unique_speakers = {
            w.speaker for w in result.words if w.speaker
        } or {s.speaker for s in getattr(result, "segments", []) if s.speaker}
        if len(unique_speakers) > speakers:
            logger.warning(
                f"Requested {speakers} speakers but transcription returned "
                f"{len(unique_speakers)} labels: {sorted(unique_speakers)}. "
                f"Use 'autosub assign-speakers' after reviewing in Aegisub."
            )

    # Step 1.5: Keyframes
    kf_ms = None
    vid_duration_ms = None
    try:
        logger.info("[Step 1.5/4] Processing Video Keyframes & Metadata...")
        from autosub.pipeline.video.keyframes import (
            get_fps,
            extract_keyframes as extract_keyframes_func,
            parse_aegisub_keyframes,
        )

        fps = get_fps(video_path)
        if fps > 0:
            import ffmpeg
            from autosub.core.ffmpeg_bin import FFPROBE_BIN

            probe = ffmpeg.probe(str(video_path), cmd=FFPROBE_BIN)
            try:
                vid_duration_ms = int(float(probe["format"]["duration"]) * 1000)
            except Exception:
                pass

            if keyframes and keyframes.exists():
                logger.info(f"Using provided keyframes: {keyframes}")
                kf_ms = parse_aegisub_keyframes(keyframes, fps)
            elif extract_keyframes:
                is_temp_kf = False
                if translate_log_dir:
                    kf_out = translate_log_dir / "keyframes.log"
                else:
                    import tempfile
                    from uuid import uuid4

                    kf_out = (
                        Path(tempfile.gettempdir())
                        / f"{video_path.stem}_{uuid4().hex[:8]}_keyframes.log"
                    )
                    is_temp_kf = True

                logger.info(f"Extracting keyframes to {kf_out}...")
                extract_keyframes_func(video_path, kf_out)
                kf_ms = parse_aegisub_keyframes(kf_out, fps)
                if is_temp_kf and kf_out.exists():
                    kf_out.unlink()
        else:
            logger.warning("No video stream found. Keyframe extraction disabled.")
    except Exception as e:
        logger.warning(f"Failed to process keyframes: {e}")

    # Step 2: Format
    try:
        logger.info("[Step 2/4] Formatting...")
        format_module.format_subtitles(
            transcript_out,
            original_ass_out,
            output_json_path=formatted_json_out,
            keyframes=kf_ms,
            video_duration_ms=vid_duration_ms,
            timing_config=final_timing,
            extensions_config=final_format_extensions,
            normalizer_config=normalizer_config,
            speaker_map=loaded_speaker_map,
            log_dir=translate_log_dir,
            enable_trace=bool(save_log),
        )
    except Exception as e:
        logger.error(f"Failed during formatting: {e}")
        raise typer.Exit(code=1)

    # Step 3: Translate
    try:
        logger.info("[Step 3/4] Translating...")
        translate_module.translate_subtitles(
            formatted_json_out,
            translated_json_out,
            output_ass_path=translated_ass_out,
            system_prompt=final_prompt,
            target_lang=target_lang,
            source_lang=source_lang,
            bilingual=bilingual,
            model=resolved_model,
            provider=resolved_provider,
            reasoning_effort=vertex_reasoning_effort,
            chunk_size=chunk_size,
            debug=mark_chunks,
            retry_chunks=retry_chunk or None,
            log_dir=translate_log_dir,
            reflow=reflow,
            reflow_engine=reflow_engine,
            reflow_model=reflow_model,
            speaker_map=loaded_speaker_map,
            min_duration_ms=final_timing.get("min_duration_ms", 500),
            enable_trace=bool(save_log),
        )
        if not translate_log_dir and formatted_json_out.exists():
            formatted_json_out.unlink()
    except Exception as e:
        logger.error(f"Failed during translation: {e}")
        raise typer.Exit(code=1)

    # Step 4: Postprocess
    try:
        logger.info("[Step 4/4] Postprocessing...")
        postprocess_module.postprocess_subtitles(
            translated_json_out,
            output_json_path=translated_json_out,
            output_ass_path=translated_ass_out,
            extensions_config=final_postprocess_extensions,
            bilingual=bilingual,
            speaker_map=loaded_speaker_map,
            min_duration_ms=final_timing.get("min_duration_ms", 500),
        )
    except Exception as e:
        logger.error(f"Failed during postprocessing: {e}")
        raise typer.Exit(code=1)

    logger.info(
        f"Pipeline completed successfully! Final output saved to {translated_ass_out}"
    )


@app.command("qa-turns")
def qa_turns_command(
    ass: Path = typer.Argument(..., exists=True, dir_okay=False),
    transcript: Path | None = typer.Option(
        None,
        "--transcript",
        exists=True,
        dir_okay=False,
        help="Word-level transcript. Defaults to the matching *_transcript.json.",
    ),
    speaker_map: Path | None = typer.Option(
        None,
        "--speaker-map",
        "-s",
        exists=True,
        dir_okay=False,
        help="Defaults to speaker_map.toml beside the ASS.",
    ),
    min_duration_ms: int = typer.Option(500, "--min-duration-ms", min=1),
    fix: bool = typer.Option(False, "--fix", help="Trim verified padding in place."),
):
    """Check quick speaker handoffs in edited ASS. Emit JSON and exit 1 for pending work."""
    from autosub.tools.turn_qa import qa_turns

    try:
        result = qa_turns(
            ass,
            transcript=transcript,
            speaker_map=speaker_map,
            min_duration_ms=min_duration_ms,
            fix=fix,
        )
    except (OSError, ValueError) as exc:
        typer.echo(json.dumps({"ok": False, "error": str(exc)}))
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["ok"]:
        raise typer.Exit(code=1)


@app.command()
def hardsub(
    video: Path = typer.Argument(
        ...,
        help="Source video to burn subtitles into.",
        exists=True,
        dir_okay=False,
    ),
    ass: Path = typer.Option(
        ...,
        "--ass",
        help="Subtitle .ass file to burn in (typically the QC'd translated subs).",
        exists=True,
        dir_okay=False,
    ),
    out: Path = typer.Option(
        None,
        "--out",
        help="Output .mp4 (defaults to <video-stem>_hardsubbed.mp4).",
    ),
    start: list[str] = typer.Option(
        None,
        "--start",
        help="Segment start (e.g. 00:09:45 or 585). Repeatable; pairs by order with --end. Omit --start/--end to hardsub the whole video.",
    ),
    end: list[str] = typer.Option(
        None,
        "--end",
        help="Segment end. Repeatable; pairs by order with --start. Gaps between segments are dropped.",
    ),
    crf: int = typer.Option(
        18, "--crf", min=0, max=51, help="libx264 CRF (lower = higher quality, larger file)."
    ),
    preset: str = typer.Option(
        "medium",
        "--preset",
        help="libx264 preset (ultrafast..veryslow). Faster preset = quicker encode, larger file.",
    ),
    detect_black: bool = typer.Option(
        True,
        "--detect-black/--no-detect-black",
        help="Warn if the output contains black intervals (fade/concat-join flashes).",
    ),
    fonts_dir: Path = typer.Option(
        None,
        "--fonts-dir",
        help="Directory of fonts for libass (fontsdir). Defaults to the .ass's own "
        "folder — drop the bundled .ttf/.otf there so styles match Aegisub. Without "
        "the exact font, libass falls back to a wrong/oversized face.",
        exists=False,
        file_okay=False,
    ),
    fade: float = typer.Option(
        0.0,
        "--fade",
        min=0.0,
        help="Fade-in/fade-out duration in seconds at segment boundaries (e.g. 0.4).",
    ),
):
    """
    Burn subtitles into a video and trim to segment(s).

    Re-encodes video (CPU-bound); a faster --preset trades quality for speed.
    """
    from autosub.pipeline.hardsub import main as hardsub_module

    if out is None:
        out = video.with_name(f"{video.stem}_hardsubbed.mp4")

    # Reuse run's paired-range parsing/validation. It yields [(None, None)] when
    # no --start/--end are given → hardsub the whole video.
    time_ranges = _normalize_time_ranges(start, end)
    # A lone --start or --end (exactly one side None) is ambiguous for hardsub —
    # reject it rather than silently hardsubbing the whole video.
    if any((s is None) != (e is None) for (s, e) in time_ranges):
        raise typer.BadParameter(
            "--start and --end must be provided together for each segment.",
            param_hint="--start/--end",
        )
    segments = [(s, e) for (s, e) in time_ranges if s is not None and e is not None]

    try:
        hardsub_module.hardsub_video(
            video,
            ass,
            out,
            segments=segments,
            crf=crf,
            preset=preset,
            detect_black=detect_black,
            fonts_dir=fonts_dir,
            fade=fade,
        )
    except Exception as e:
        logger.error(f"Error during hardsub: {e}")
        raise typer.Exit(code=1)

    logger.info(f"Hardsub complete! Output saved to {out}")


@app.command(rich_help_panel="Utilities")
def align(
    target: Path = typer.Argument(
        ...,
        help="Subtitle JSON file (_postprocessed.json, _translated.json, or _formatted.json) to re-align.",
        exists=True,
        dir_okay=False,
    ),
    video: Path = typer.Option(
        None,
        "--video",
        "-v",
        help="Optional media file (.mkv/.mp4/.mp3) for companion .vtt lookup or waveform onset snapping.",
        exists=True,
        dir_okay=False,
    ),
    ass: Path = typer.Option(
        None,
        "--ass",
        "-a",
        help="Optional .ass file to sync manual text edits from and re-render with aligned timestamps.",
        exists=False,
        dir_okay=False,
    ),
    vtt: Path = typer.Option(
        None,
        "--vtt",
        help="Optional YouTube .vtt caption file (auto-discovered or fetched via yt-dlp if omitted).",
        exists=True,
        dir_okay=False,
    ),
    youtube_url: str = typer.Option(
        None,
        "--youtube-url",
        "--youtube",
        help="YouTube URL or 11-char Video ID to fetch .vtt captions from via yt-dlp (auto-discovered from notes.md if omitted).",
    ),
    speaker_map: Path = typer.Option(
        None,
        "--speaker-map",
        "-s",
        help="Path to speaker_map.toml for per-slot timing rules and ASS style rendering.",
        exists=True,
        dir_okay=False,
    ),
):
    """
    Phonetic-align subtitle timestamps against YouTube captions (.vtt / yt-dlp) or audio waveform.
    """
    from autosub.core.speaker_map import load_speaker_map
    from autosub.pipeline.transcribe.align import align_subtitle_document

    loaded_speaker_map = load_speaker_map(speaker_map) if speaker_map else None
    doc = align_subtitle_document(
        target,
        media_path=video,
        ass_path=ass,
        vtt_path=vtt,
        youtube_url=youtube_url,
        speaker_map=loaded_speaker_map,
    )
    logger.info(f"Aligned {len(doc.cues)} cues in {target}")



if __name__ == "__main__":
    app()
