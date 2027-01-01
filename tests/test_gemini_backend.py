import importlib
import threading

import pytest

from autosub.core.schemas import (
    TranscriptionMetadata,
    TranscriptionResult,
    TranscriptionSegment,
)
from autosub.pipeline.transcribe import gemini_backend
from autosub.pipeline.transcribe import main as transcribe_main


class _ApiError(Exception):
    """Stands in for google-genai's APIError, which carries the HTTP status as `code`."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def test_depleted_credit_is_billing_even_under_429():
    depleted = _ApiError(
        429, "429 RESOURCE_EXHAUSTED. Your prepayment credits are depleted."
    )
    assert gemini_backend._is_billing(depleted)
    assert not gemini_backend._is_rate_limit(depleted)
    per_minute = _ApiError(
        429, "429 RESOURCE_EXHAUSTED. Quota exceeded for requests per minute."
    )
    assert gemini_backend._is_rate_limit(per_minute)
    assert not gemini_backend._is_billing(per_minute)


@pytest.mark.parametrize(
    "raw, expected", [("", 7), ("3", 3), ("ten", 7), ("0", 7), ("-5", 7)]
)
def test_env_knobs_fall_back_instead_of_failing(monkeypatch, raw, expected):
    monkeypatch.setenv("AUTOSUB_TEST_KNOB", raw)
    assert gemini_backend._env_int("AUTOSUB_TEST_KNOB", 7) == expected


def test_a_bad_env_value_does_not_break_importing_the_backend(monkeypatch):
    monkeypatch.setenv("AUTOSUB_GEMINI_RATE_LIMIT_WAITS", "ten")
    importlib.reload(gemini_backend)


def test_requests_share_one_process_wide_cap(monkeypatch):
    monkeypatch.setenv("AUTOSUB_GEMINI_CONCURRENCY", "2")
    monkeypatch.setattr(gemini_backend, "_request_semaphore", None)
    slot = gemini_backend._request_slot()
    monkeypatch.setenv(
        "AUTOSUB_GEMINI_CONCURRENCY", "6"
    )  # a later read cannot split the cap
    assert slot is gemini_backend._request_slot()
    slot = gemini_backend._request_slot()
    assert slot is gemini_backend._request_slot()
    assert slot.acquire(blocking=False) and slot.acquire(blocking=False)
    assert not slot.acquire(blocking=False)
    slot.release()
    slot.release()


def _retry_chunk(tmp_path, **overrides):
    chunk = tmp_path / "chunk.mp3"
    chunk.write_bytes(b"mp3")
    kwargs = dict(
        project_id="",
        location="global",
        model_name="gemini-test",
        chunk_idx=0,
        chunk_count=1,
        chunk_path=chunk,
        chunk_start=0.0,
        chunk_end=60.0,
        total_duration=60.0,
        language_code="ja-JP",
        speaker_entries=[],
        aliases={},
        num_speakers=None,
        vocabulary=None,
    )
    kwargs.update(overrides)
    return gemini_backend._transcribe_chunk_with_retries(**kwargs)


@pytest.fixture
def no_network(monkeypatch):
    client = type("Client", (), {"close": lambda self: None})()
    monkeypatch.setattr(gemini_backend, "_make_client", lambda *a: client)
    sleeps: list[float] = []
    monkeypatch.setattr(gemini_backend.time, "sleep", sleeps.append)
    return sleeps


def test_tokens_from_a_failed_attempt_are_counted(tmp_path, monkeypatch, no_network):
    calls = []

    def stream(*, usage, **_):
        calls.append(1)
        usage.update(prompt=100, output=40, thoughts=5)
        if len(calls) == 1:
            raise ValueError("response did not match the schema")
        return []

    monkeypatch.setattr(gemini_backend, "_call_gemini_stream", stream)
    usage: dict[str, int] = {}
    _retry_chunk(tmp_path, usage_out=usage)
    assert usage == {"prompt": 200, "output": 80, "thoughts": 10}


def test_depleted_credit_stops_at_once(tmp_path, monkeypatch, no_network):
    def stream(**_):
        raise _ApiError(429, "Your prepayment credits are depleted.")

    monkeypatch.setattr(gemini_backend, "_call_gemini_stream", stream)
    with pytest.raises(gemini_backend.GeminiDailyQuotaError, match="prepaid credit"):
        _retry_chunk(tmp_path)
    assert no_network == []  # no rate-limit waits


def test_api_key_needs_no_project_and_usage_sums_across_ranges(tmp_path, monkeypatch):
    video = tmp_path / "video.mp4"
    video.write_text("fake", encoding="utf-8")
    monkeypatch.setattr(transcribe_main, "PROJECT_ID", None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        transcribe_main.audio,
        "extract_audio",
        lambda *a, **k: tmp_path / f"{threading.get_ident()}-{a[1]}.wav",
    )
    monkeypatch.setattr(
        transcribe_main.audio, "get_audio_duration", lambda *a, **k: 5.0
    )

    def fake_transcribe_file(path, **kwargs):
        return TranscriptionResult(
            words=[],
            segments=[
                TranscriptionSegment(
                    text="x", start_time=1.0, end_time=2.0, words=[], kind="segment"
                )
            ],
            metadata=TranscriptionMetadata(
                backend="gemini",
                language="ja-JP",
                model="gemini-test",
                usage={"prompt": 10, "output": 4, "thoughts": 1, "uncounted_chunks": 0},
            ),
        )

    monkeypatch.setattr(
        transcribe_main.gemini_backend, "transcribe_file", fake_transcribe_file
    )
    result = transcribe_main.transcribe(
        video,
        tmp_path / "transcript.json",
        transcription_backend="gemini",
        time_ranges=[("0", "5"), ("10", "15"), ("20", "25")],
        gemini_model="gemini-test",
    )
    assert result.metadata.usage == {
        "prompt": 30,
        "output": 12,
        "thoughts": 3,
        "uncounted_chunks": 0,
    }


def _per_minute_429(**_):
    raise _ApiError(
        429, "429 RESOURCE_EXHAUSTED. Quota exceeded for requests per minute."
    )


def test_vertex_429_keeps_the_short_backoff(tmp_path, monkeypatch, no_network):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(gemini_backend, "_call_gemini_stream", _per_minute_429)
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        _retry_chunk(tmp_path)
    assert no_network == [4.0, 8.0]


def test_free_tier_429_waits_out_the_minute(tmp_path, monkeypatch, no_network):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    calls = []

    def stream(**kwargs):
        calls.append(1)
        if len(calls) == 1:
            _per_minute_429()
        return []

    monkeypatch.setattr(gemini_backend, "_call_gemini_stream", stream)
    _retry_chunk(tmp_path)
    assert no_network == [gemini_backend.RATE_LIMIT_WAIT_SECONDS]
