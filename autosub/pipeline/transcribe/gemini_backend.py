from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal

from google import genai
from google.genai import types
from pydantic import BaseModel

from autosub.core.ffmpeg_bin import FFMPEG_BIN
from autosub.core.schemas import (
    TranscriptionMetadata,
    TranscriptionResult,
    TranscriptionSegment,
)
from autosub.pipeline.transcribe import audio as audio_utils

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_TRANSCRIBE_MODEL = "gemini-4-carbon"
DEFAULT_GEMINI_CHUNK_SECONDS = 60.0
SILENCE_SEARCH_WINDOW_SECONDS = 12.0
CHUNK_REQUEST_TIMEOUT_MS = 180_000

# With GEMINI_API_KEY set, chunks go to the Gemini Developer API (an AI Studio key, whose free tier
# covers the Flash models) instead of Vertex AI. The free tier's per-minute caps are low, so its
# concurrency (_max_concurrent_chunks) and rate-limit patience are separate knobs.
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
MAX_CONCURRENT_GEMINI_CHUNKS = 6
FREE_TIER_CONCURRENT_CHUNKS = 2
MAX_CHUNK_ATTEMPTS = 3
# A 429 (per-minute cap) is retried after a minute, up to AUTOSUB_GEMINI_RATE_LIMIT_WAITS times
# (default 10), without spending the ordinary attempts. A daily cap ("per day" in the message) isn't
# retried: rerun tomorrow, finished chunks are checkpointed.
DEFAULT_RATE_LIMIT_WAITS = 10
RATE_LIMIT_WAIT_SECONDS = 65.0


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    """An integer knob, read at call time (after .env is loaded). A bad value warns and falls back to
    the default rather than breaking every transcribe backend."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Ignoring %s=%r (not an integer); using %d.", name, raw, default)
        return default
    if value < minimum:
        logger.warning("Ignoring %s=%d (below %d); using %d.", name, value, minimum, default)
        return default
    return value


def _max_concurrent_chunks() -> int:
    """AUTOSUB_GEMINI_CONCURRENCY, else 2 with an API key (low per-minute caps) or 6 on Vertex."""
    default = FREE_TIER_CONCURRENT_CHUNKS if _uses_api_key() else MAX_CONCURRENT_GEMINI_CHUNKS
    return _env_int("AUTOSUB_GEMINI_CONCURRENCY", default)


# Requests in flight are capped process-wide, not per transcribe_file call: time ranges transcribe in
# parallel, and the free tier's per-minute cap is per key. One semaphore, sized on first use (after
# .env is loaded), so the cap can never split into several.
_request_semaphore: threading.BoundedSemaphore | None = None
_request_semaphore_lock = threading.Lock()


def _request_slot() -> threading.BoundedSemaphore:
    global _request_semaphore
    with _request_semaphore_lock:
        if _request_semaphore is None:
            _request_semaphore = threading.BoundedSemaphore(_max_concurrent_chunks())
        return _request_semaphore


def _uses_api_key() -> bool:
    return bool(os.environ.get(GEMINI_API_KEY_ENV, "").strip())


class GeminiDailyQuotaError(RuntimeError):
    """The API key's requests-per-day cap is used up."""


def _make_client(project_id: str, location: str) -> genai.Client:
    http_options = types.HttpOptions(timeout=CHUNK_REQUEST_TIMEOUT_MS)
    api_key = os.environ.get(GEMINI_API_KEY_ENV, "").strip()
    if api_key:
        return genai.Client(api_key=api_key, http_options=http_options)
    return genai.Client(vertexai=True, project=project_id, location=location, http_options=http_options)


def _status(exc: Exception) -> int | None:
    """The HTTP status of a google-genai APIError (its `code`), else None."""
    code = getattr(exc, "code", None)
    return code if isinstance(code, int) else None


def _is_billing(exc: Exception) -> bool:
    """The key's project bills by prepaid credit and has none left (not a free-tier key). Reported as
    402, or with the prepayment message under another status such as 429, where waiting never helps."""
    return _status(exc) == 402 or "prepayment credits" in str(exc).lower()


def _is_rate_limit(exc: Exception) -> bool:
    """429 / RESOURCE_EXHAUSTED, by the error's status rather than any "429" in its message."""
    if _is_billing(exc):
        return False
    status = _status(exc)
    if status is not None:
        return status == 429
    return "RESOURCE_EXHAUSTED" in str(exc)


def _is_daily_quota(exc: Exception) -> bool:
    text = str(exc).lower()
    return _is_rate_limit(exc) and ("per day" in text or "perday" in text or "requests_per_day" in text)
VALID_ROLES = {"host", "listener_mail", "host_meta"}


class _UtteranceSchema(BaseModel):
    start_time: float
    end_time: float
    speaker: str
    text: str


class _TranscriptChunkSchema(BaseModel):
    utterances: list[_UtteranceSchema]


class _AnnotatedUtteranceSchema(BaseModel):
    start_time: float
    end_time: float
    speaker: str
    text: str
    role: Literal["host", "listener_mail", "host_meta"] | None = None
    corner: str | None = None


class _AnnotatedTranscriptChunkSchema(BaseModel):
    utterances: list[_AnnotatedUtteranceSchema]


def _detect_silences(audio_path: Path) -> list[tuple[float, float]]:
    """Detect quiet intervals using ffmpeg silencedetect."""
    cmd = [
        FFMPEG_BIN,
        "-hide_banner",
        "-nostats",
        "-i",
        str(audio_path),
        "-af",
        "silencedetect=noise=-32dB:d=0.35",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    output = proc.stderr or ""
    starts: list[float] = []
    intervals: list[tuple[float, float]] = []
    for line in output.splitlines():
        m_start = re.search(r"silence_start:\s*([0-9.]+)", line)
        if m_start:
            starts.append(float(m_start.group(1)))
            continue
        m_end = re.search(r"silence_end:\s*([0-9.]+)", line)
        if m_end and starts:
            intervals.append((starts.pop(0), float(m_end.group(1))))
    return intervals


def _plan_chunk_boundaries(
    duration: float,
    chunk_seconds: float,
    silences: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Return (start, end) intervals split on pauses near chunk_seconds multiples."""
    if duration <= chunk_seconds + 15.0:
        return [(0.0, duration)]

    boundaries: list[float] = [0.0]
    cursor = 0.0
    while duration - cursor > chunk_seconds + 15.0:
        target = cursor + chunk_seconds
        best_mid = target
        best_dist = SILENCE_SEARCH_WINDOW_SECONDS + 1.0
        for s_start, s_end in silences:
            mid = 0.5 * (s_start + s_end)
            if mid <= cursor + 30.0 or mid >= duration - 15.0:
                continue
            dist = abs(mid - target)
            if dist <= SILENCE_SEARCH_WINDOW_SECONDS and dist < best_dist:
                best_dist = dist
                best_mid = mid
        boundaries.append(best_mid)
        cursor = best_mid
    boundaries.append(duration)
    return list(zip(boundaries[:-1], boundaries[1:]))


def _extract_mp3_chunk(
    audio_path: Path, start: float, end: float, out_path: Path
) -> None:
    cmd = [
        FFMPEG_BIN,
        "-y",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{max(0.1, end - start):.3f}",
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "64k",
        "-loglevel",
        "error",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to encode MP3 chunk [{start:.2f}, {end:.2f}]: {proc.stderr}"
        )


def _speaker_entries(speaker_map: dict[str, dict] | None) -> list[dict[str, str]]:
    if not speaker_map:
        return []
    seen: set[str] = set()
    entries: list[dict[str, str]] = []
    for entry in speaker_map.values():
        name = str(entry.get("name") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        entries.append(
            {
                "name": name,
                "character": str(entry.get("character") or "").strip(),
            }
        )
    return entries


def _build_speaker_alias_map(entries: list[dict[str, str]]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for entry in entries:
        name = entry["name"]
        aliases[name.lower()] = name
        if entry["character"]:
            aliases[entry["character"].lower()] = name
    return aliases


def _canonicalize_speaker(raw_speaker: str, aliases: dict[str, str]) -> str:
    cleaned = raw_speaker.strip()
    if not cleaned:
        return raw_speaker
    if cleaned.lower() in aliases:
        return aliases[cleaned.lower()]
    for alias_key, canonical in aliases.items():
        if alias_key in cleaned.lower():
            return canonical
    return cleaned


def _canonicalize_corner(
    raw_corner: str | None, valid_corners: dict[str, str]
) -> str | None:
    if not raw_corner or not valid_corners:
        return None
    cleaned = raw_corner.strip()
    if not cleaned:
        return None
    return valid_corners.get(cleaned.lower())


def _dedup_segment_corners(
    segments: list[TranscriptionSegment],
) -> list[TranscriptionSegment]:
    """Collapse consecutive duplicate corner transitions across chunk boundaries."""
    last_corner: str | None = None
    deduped: list[TranscriptionSegment] = []
    for seg in segments:
        if seg.corner is not None and seg.corner == last_corner:
            deduped.append(seg.model_copy(update={"corner": None}))
        else:
            deduped.append(seg)
            if seg.corner is not None:
                last_corner = seg.corner
    return deduped


def _build_chunk_prompt(
    *,
    chunk_idx: int,
    chunk_count: int,
    chunk_start: float,
    chunk_end: float,
    total_duration: float,
    language_code: str,
    speaker_entries: list[dict[str, str]],
    num_speakers: int | None,
    vocabulary: list[str] | None,
    classify_roles: bool = False,
    corners: list[dict] | None = None,
) -> str:
    chunk_duration = chunk_end - chunk_start
    if speaker_entries:
        speaker_lines = []
        allowed_names = []
        for entry in speaker_entries:
            allowed_names.append(f'"{entry["name"]}"')
            desc = (
                f' (voice of {entry["character"]})' if entry["character"] else ""
            )
            speaker_lines.append(f'- "{entry["name"]}"{desc}')
        speaker_block = (
            "Speakers in this recording:\n"
            + "\n".join(speaker_lines)
            + f"\nLabel `speaker` strictly as one of: {', '.join(allowed_names)}.\n"
        )
    elif num_speakers and num_speakers > 0:
        labels = ", ".join(f'"Speaker {i + 1}"' for i in range(num_speakers))
        speaker_block = (
            f"There are up to {num_speakers} speakers. "
            f"Label `speaker` consistently as {labels}.\n"
        )
    else:
        speaker_block = (
            'Label distinct speakers consistently as "Speaker 1", "Speaker 2", etc.\n'
        )

    vocab_block = ""
    if vocabulary:
        # AUTOSUB_GEMINI_VOCAB_LIMIT (default 100): a profile with a long list of names (a franchise's
        # song titles) raises it so Gemini spells them as written rather than by sound.
        limit = _env_int("AUTOSUB_GEMINI_VOCAB_LIMIT", 100)
        terms = ", ".join(vocabulary[:limit])
        vocab_block = f"Domain vocabulary / spellings to preserve when spoken: {terms}.\n"

    extra_blocks = ""
    if classify_roles:
        extra_blocks += (
            "\nDiscourse role (`role` field):\n"
            '- "host": host live speech, banter, reactions, or monologue.\n'
            '- "listener_mail": text from a listener letter/email/message being read aloud (use vocal reading cadence + content cues).\n'
            '- "host_meta": host framing around listener mail (introducing the sender/radio name or closing phrases like "といただきました").\n'
            '- If a host echoes/answers a listener greeting immediately afterward, the host reply is "host", not "listener_mail".\n'
        )

    if corners:
        seg_lines = []
        for seg in corners:
            line = f'- "{seg["name"]}": {seg.get("description", "")}'
            if seg.get("cues"):
                line += f" (cues: {', '.join(seg['cues'])})"
            seg_lines.append(line)
        extra_blocks += (
            "\nProgram segments (`corner` field):\n"
            + "\n".join(seg_lines)
            + "\nCorner rules:\n"
            "- Set `corner` to the exact segment name ONLY on the FIRST utterance where the program genuinely transitions into that segment (listening for both spoken cues and audio jingles/BGM shifts).\n"
            "- Set `corner` to null on all continuing lines within an ongoing segment.\n"
            "- Passing mentions or previews of another segment (e.g. mentioning the Ending earlier in the show) are NOT transitions — leave `corner` null.\n"
        )

    return (
        f"Transcribe chunk {chunk_idx + 1}/{chunk_count} "
        f"[{chunk_start:.0f}s - {chunk_end:.0f}s of {total_duration:.0f}s total] "
        f"of this {language_code} audio verbatim into subtitle-sized spoken turns "
        "with accurate timestamps and speaker labels.\n\n"
        f"{speaker_block}\n"
        "Requirements:\n"
        "1. Segment into natural spoken clauses/turns (typically 1-6 seconds each). "
        "Do NOT merge long multi-sentence passages into single blocks.\n"
        f"2. Output `start_time` and `end_time` in float seconds relative to the start of this clip "
        f"(0.00 to {chunk_duration:.2f}), tightly aligned to actual speech onset and offset.\n"
        "3. Combine acoustic voice identity with conversational semantics: a person addressed by name "
        "or asked a question is usually NOT the speaker of that line (the addressee speaks next); "
        "self-introductions identify the speaker; separate quick reactions and overlapping backchannels "
        "onto their own turns with the voice that spoke them.\n"
        "4. Use natural punctuation (for Japanese: 。！？、). "
        "If an instrumental/sung music segment plays with no host talking over it, skip sung song lyrics "
        "and do not hallucinate dialogue.\n"
        f"{vocab_block}{extra_blocks}"
    )


def _call_gemini_stream(
    *,
    client: genai.Client,
    model_name: str,
    audio_bytes: bytes,
    prompt: str,
    chunk_duration: float,
    annotated: bool = False,
    usage: dict[str, int] | None = None,
) -> list[_AnnotatedUtteranceSchema]:
    schema = _AnnotatedTranscriptChunkSchema if annotated else _TranscriptChunkSchema
    parts: list[str] = []
    usage_meta = None
    for chunk in client.models.generate_content_stream(
        model=model_name,
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type="audio/mp3"),
            prompt,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.1,
            thinking_config=types.ThinkingConfig(thinking_level="LOW"),
        ),
    ):
        if chunk.text:
            parts.append(chunk.text)
        if getattr(chunk, "usage_metadata", None) is not None:
            usage_meta = chunk.usage_metadata
    if usage is not None and usage_meta is not None:
        usage["prompt"] = int(usage_meta.prompt_token_count or 0)
        usage["output"] = int(usage_meta.candidates_token_count or 0)
        usage["thoughts"] = int(getattr(usage_meta, "thoughts_token_count", 0) or 0)

    raw_text = "".join(parts).strip()
    if not raw_text:
        raise RuntimeError(
            f"Gemini model '{model_name}' returned an empty transcription response."
        )
    parsed = schema.model_validate_json(raw_text)
    cleaned: list[_AnnotatedUtteranceSchema] = []
    for utt in parsed.utterances:
        text = utt.text.strip()
        if not text:
            continue
        start = max(0.0, min(float(utt.start_time), chunk_duration))
        end = max(0.0, min(float(utt.end_time), chunk_duration))
        if end <= start:
            continue
        cleaned.append(
            _AnnotatedUtteranceSchema(
                start_time=start,
                end_time=end,
                speaker=utt.speaker.strip(),
                text=text,
                role=getattr(utt, "role", None),
                corner=getattr(utt, "corner", None),
            )
        )
    return cleaned


def _transcribe_chunk_with_retries(
    *,
    project_id: str,
    location: str,
    model_name: str,
    chunk_idx: int,
    chunk_count: int,
    chunk_path: Path,
    chunk_start: float,
    chunk_end: float,
    total_duration: float,
    language_code: str,
    speaker_entries: list[dict[str, str]],
    aliases: dict[str, str],
    num_speakers: int | None,
    vocabulary: list[str] | None,
    classify_roles: bool = False,
    corners: list[dict] | None = None,
    valid_corners: dict[str, str] | None = None,
    usage_out: dict[str, int] | None = None,
) -> list[TranscriptionSegment]:
    chunk_duration = chunk_end - chunk_start
    annotated = bool(classify_roles or corners)
    prompt = _build_chunk_prompt(
        chunk_idx=chunk_idx,
        chunk_count=chunk_count,
        chunk_start=chunk_start,
        chunk_end=chunk_end,
        total_duration=total_duration,
        language_code=language_code,
        speaker_entries=speaker_entries,
        num_speakers=num_speakers,
        vocabulary=vocabulary,
        classify_roles=classify_roles,
        corners=corners,
    )
    audio_bytes = chunk_path.read_bytes()

    last_exc: Exception | None = None
    attempt = 0
    rate_waits = 0
    max_rate_waits = _env_int("AUTOSUB_GEMINI_RATE_LIMIT_WAITS", DEFAULT_RATE_LIMIT_WAITS, minimum=0)
    while attempt < MAX_CHUNK_ATTEMPTS:
        attempt += 1
        client = _make_client(project_id, location)
        t0 = time.monotonic()
        # Filled once the stream completes, so an attempt that then fails validation is counted too:
        # its tokens were billed all the same.
        usage: dict[str, int] = {}
        try:
            logger.info(
                "Gemini chunk %d/%d [%.1fs - %.1fs] starting (attempt %d/%d)...",
                chunk_idx + 1,
                chunk_count,
                chunk_start,
                chunk_end,
                attempt,
                MAX_CHUNK_ATTEMPTS,
            )
            with _request_slot():
                utterances = _call_gemini_stream(
                    client=client,
                    model_name=model_name,
                    audio_bytes=audio_bytes,
                    prompt=prompt,
                    chunk_duration=chunk_duration,
                    annotated=annotated,
                    usage=usage,
                )
            elapsed = time.monotonic() - t0
            logger.info(
                "Gemini chunk %d/%d finished in %.1fs (%d segments).",
                chunk_idx + 1,
                chunk_count,
                elapsed,
                len(utterances),
            )
            corner_map = valid_corners or {}
            return [
                TranscriptionSegment(
                    text=utt.text,
                    start_time=utt.start_time + chunk_start,
                    end_time=utt.end_time + chunk_start,
                    words=[],
                    speaker=_canonicalize_speaker(utt.speaker, aliases),
                    role=(
                        utt.role
                        if classify_roles and utt.role in VALID_ROLES
                        else None
                    ),
                    corner=_canonicalize_corner(utt.corner, corner_map),
                    confidence=None,
                    kind="segment",
                )
                for utt in utterances
            ]
        except Exception as exc:
            last_exc = exc
            if _is_billing(exc):
                raise GeminiDailyQuotaError(
                    f"Gemini chunk {chunk_idx + 1}: the API key's project is out of prepaid credit ({exc}). "
                    "Use a key from a project without billing (free tier) or add credit."
                ) from exc
            if _is_daily_quota(exc):
                raise GeminiDailyQuotaError(
                    f"Gemini chunk {chunk_idx + 1}: daily request quota used up ({exc}). "
                    "Rerun after the quota resets; finished chunks are checkpointed."
                ) from exc
            # The minute-long wait is for the free tier's per-minute cap. On Vertex a 429 is
            # brief shared-quota pressure and keeps the ordinary short backoff below.
            if _uses_api_key() and _is_rate_limit(exc) and rate_waits < max_rate_waits:
                rate_waits += 1
                attempt -= 1  # a per-minute cap isn't the chunk's fault
                logger.warning(
                    "Gemini chunk %d/%d hit a rate limit; waiting %.0fs (%d/%d).",
                    chunk_idx + 1,
                    chunk_count,
                    RATE_LIMIT_WAIT_SECONDS,
                    rate_waits,
                    max_rate_waits,
                )
                time.sleep(RATE_LIMIT_WAIT_SECONDS)
                continue
            logger.warning(
                "Gemini chunk %d/%d failed on attempt %d/%d: %s",
                chunk_idx + 1,
                chunk_count,
                attempt,
                MAX_CHUNK_ATTEMPTS,
                exc,
            )
            if attempt < MAX_CHUNK_ATTEMPTS:
                time.sleep(min(20.0, 4.0 * attempt))
        finally:
            if usage_out is not None:
                for key, count in usage.items():
                    usage_out[key] = usage_out.get(key, 0) + count
            try:
                client.close()
            except Exception:
                logger.debug("Failed to close Gemini client cleanly.", exc_info=True)

    raise RuntimeError(
        f"Gemini chunk {chunk_idx + 1} failed after {MAX_CHUNK_ATTEMPTS} attempts: {last_exc}"
    ) from last_exc


def transcribe_file(
    audio_path: Path,
    *,
    project_id: str,
    language_code: str = "ja-JP",
    model_name: str = DEFAULT_GEMINI_TRANSCRIBE_MODEL,
    location: str = "global",
    vocabulary: list[str] | None = None,
    num_speakers: int | None = None,
    speaker_map: dict[str, dict] | None = None,
    chunk_seconds: float = DEFAULT_GEMINI_CHUNK_SECONDS,
    checkpoint_dir: Path | None = None,
    classify_roles: bool = False,
    corners: list[dict] | None = None,
    source_media_path: Path | None = None,
    youtube_url: str | None = None,
    time_offset: float = 0.0,
) -> TranscriptionResult:
    """Transcribe an audio file using a multimodal Gemini model on Vertex AI."""
    duration = audio_utils.get_audio_duration(audio_path)
    silences = _detect_silences(audio_path) if duration > chunk_seconds else []
    planned = _plan_chunk_boundaries(duration, chunk_seconds, silences)
    speaker_entries = _speaker_entries(speaker_map)
    aliases = _build_speaker_alias_map(speaker_entries)
    valid_corners = {
        str(c["name"]).strip().lower(): str(c["name"]).strip()
        for c in (corners or [])
        if c.get("name")
    }

    logger.info(
        "Gemini (%s) transcription planned %d chunk(s) across %.1fs of audio, via %s.",
        model_name,
        len(planned),
        duration,
        f"the Gemini Developer API ({GEMINI_API_KEY_ENV} is set)" if _uses_api_key() else "Vertex AI",
    )
    vocab_limit = _env_int("AUTOSUB_GEMINI_VOCAB_LIMIT", 100)
    if vocabulary and len(vocabulary) > vocab_limit:
        logger.warning(
            "Gemini gets the first %d of %d vocabulary terms; raise AUTOSUB_GEMINI_VOCAB_LIMIT to send the rest.",
            vocab_limit,
            len(vocabulary),
        )

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    chunk_segments: dict[int, list[TranscriptionSegment]] = {}
    chunk_usage: dict[int, dict[str, int]] = {}
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        chunk_jobs: list[tuple[int, float, float, Path]] = []
        for idx, (start, end) in enumerate(planned):
            ckpt_file = (
                checkpoint_dir / f"chunk_{idx:03d}.json" if checkpoint_dir else None
            )
            if ckpt_file and ckpt_file.exists():
                try:
                    cached = json.loads(ckpt_file.read_text(encoding="utf-8"))
                    if (
                        abs(float(cached.get("start", -1)) - start) < 0.05
                        and abs(float(cached.get("end", -1)) - end) < 0.05
                    ):
                        chunk_segments[idx] = [
                            TranscriptionSegment(**s) for s in cached["segments"]
                        ]
                        if cached.get("usage"):
                            chunk_usage[idx] = cached["usage"]
                        logger.info(
                            "Gemini chunk %d/%d loaded from checkpoint (%d segments).",
                            idx + 1,
                            len(planned),
                            len(chunk_segments[idx]),
                        )
                        continue
                except Exception:
                    logger.debug("Ignoring stale/corrupt checkpoint %s", ckpt_file)
            mp3_path = tmp_path / f"chunk_{idx:03d}.mp3"
            _extract_mp3_chunk(audio_path, start, end, mp3_path)
            chunk_jobs.append((idx, start, end, mp3_path))

        max_workers = min(_max_concurrent_chunks(), max(1, len(chunk_jobs)))
        if chunk_jobs:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                usage_by_idx = {idx: {} for idx, _, _, _ in chunk_jobs}
                futures = {
                    executor.submit(
                        _transcribe_chunk_with_retries,
                        project_id=project_id,
                        location=location,
                        model_name=model_name,
                        chunk_idx=idx,
                        chunk_count=len(planned),
                        chunk_path=mp3_path,
                        chunk_start=start,
                        chunk_end=end,
                        total_duration=duration,
                        language_code=language_code,
                        speaker_entries=speaker_entries,
                        aliases=aliases,
                        num_speakers=num_speakers,
                        vocabulary=vocabulary,
                        classify_roles=classify_roles,
                        corners=corners,
                        valid_corners=valid_corners,
                        usage_out=usage_by_idx[idx],
                    ): (idx, start, end)
                    for idx, start, end, mp3_path in chunk_jobs
                }
                failures: list[BaseException] = []
                for future in as_completed(futures):
                    idx, start, end = futures[future]
                    if future.cancelled():
                        continue
                    try:
                        segs = future.result()
                    except Exception as exc:  # keep checkpointing the chunks that did finish
                        failures.append(exc)
                        if isinstance(exc, GeminiDailyQuotaError):
                            # Out of quota or credit: queued chunks would only fail the same way.
                            # Chunks already running still finish and are checkpointed.
                            for pending in futures:
                                pending.cancel()
                        continue
                    chunk_segments[idx] = segs
                    if usage_by_idx[idx]:
                        chunk_usage[idx] = usage_by_idx[idx]
                    if checkpoint_dir is not None:
                        ckpt_file = checkpoint_dir / f"chunk_{idx:03d}.json"
                        ckpt_file.write_text(
                            json.dumps(
                                {
                                    "start": start,
                                    "end": end,
                                    "segments": [s.model_dump() for s in segs],
                                    "usage": usage_by_idx[idx],
                                },
                                ensure_ascii=False,
                            ),
                            encoding="utf-8",
                        )
                if failures:
                    daily = [f for f in failures if isinstance(f, GeminiDailyQuotaError)]
                    raise (daily or failures)[0]

    all_segments: list[TranscriptionSegment] = []
    for idx in sorted(chunk_segments):
        all_segments.extend(chunk_segments[idx])
    all_segments.sort(key=lambda seg: (seg.start_time, seg.end_time))
    if corners:
        all_segments = _dedup_segment_corners(all_segments)

    from autosub.pipeline.transcribe.align import (
        align_segments_to_vtt,
        ensure_companion_vtt,
        snap_segments_to_waveform_onsets,
    )

    lookup_path = source_media_path or audio_path
    companion_vtt = ensure_companion_vtt(
        lookup_path,
        youtube_url=youtube_url,
        lang=language_code,
    )
    if companion_vtt is not None:
        all_segments = align_segments_to_vtt(
            all_segments,
            companion_vtt,
            chunk_boundaries=planned,
            time_offset=time_offset,
        )
    else:
        all_segments = snap_segments_to_waveform_onsets(all_segments, audio_path)

    if checkpoint_dir is not None and checkpoint_dir.exists():
        for p in checkpoint_dir.glob("chunk_*.json"):
            p.unlink(missing_ok=True)
        try:
            checkpoint_dir.rmdir()
        except OSError:
            pass

    usage = {k: sum(u.get(k, 0) for u in chunk_usage.values()) for k in ("prompt", "output", "thoughts")}
    usage["uncounted_chunks"] = len(planned) - len(chunk_usage)
    logger.info("Gemini usage: %s", usage)
    all_words = [w for seg in all_segments for w in seg.words]
    return TranscriptionResult(
        words=all_words,
        segments=all_segments,
        metadata=TranscriptionMetadata(
            backend="gemini",
            language=language_code,
            model=model_name,
            usage=usage,
        ),
    )
