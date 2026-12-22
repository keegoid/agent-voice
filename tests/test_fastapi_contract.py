from __future__ import annotations

import concurrent.futures
import io
import json
import logging
import os
import subprocess
import sys
import threading
import time
import warnings
import wave
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.public_contract import PUBLIC_VOICES, locate_fastapi_app, patch_generation

fastapi_testclient = pytest.importorskip("fastapi.testclient")
TestClient = fastapi_testclient.TestClient


def _json_response_field(data: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in data:
            return data[name]
    raise AssertionError(f"missing any of fields: {names}; got {data}")


def test_health_reports_status_model_and_public_voices_without_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    app = locate_fastapi_app()
    import agent_voice.server as server

    def fail_if_loaded(*_args: Any, **_kwargs: Any) -> bytes:
        raise AssertionError("health must not trigger speech generation or model loading")

    patch_generation(monkeypatch, app, fail_if_loaded)
    monkeypatch.setattr(server, "get_stt_model", fail_if_loaded)
    client = TestClient(app)

    response = client.get("/v1/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["muted"] is False
    assert _json_response_field(data, "model", "model_id", "tts_model_id")
    assert data["stt_model_id"]
    assert data["stt_processor_id"]
    voices = set(_json_response_field(data, "voices", "available_voices", "public_voices"))
    assert PUBLIC_VOICES == voices


def test_mute_endpoints_persist_state(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_VOICE_MUTE_STATE", str(tmp_path / "mute.json"))
    monkeypatch.delenv("AGENT_VOICE_MUTED", raising=False)
    client = TestClient(locate_fastapi_app())

    assert client.get("/v1/mute").json()["muted"] is False

    enabled = client.post("/v1/mute", json={"muted": True})
    assert enabled.status_code == 200
    assert enabled.json()["muted"] is True
    assert json.loads((tmp_path / "mute.json").read_text(encoding="utf-8"))["muted"] is True

    toggled = client.post("/v1/mute/toggle")
    assert toggled.status_code == 200
    assert toggled.json()["muted"] is False


def test_mute_endpoints_reject_writes_when_env_override_is_set(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = tmp_path / "mute.json"
    monkeypatch.setenv("AGENT_VOICE_MUTE_STATE", str(state))
    monkeypatch.setenv("AGENT_VOICE_MUTED", "true")
    client = TestClient(locate_fastapi_app())

    assert client.get("/v1/mute").json()["source"] == "env"

    direct = client.post("/v1/mute", json={"muted": False})
    toggled = client.post("/v1/mute/toggle")

    assert direct.status_code == 409
    assert toggled.status_code == 409
    assert not state.exists()


def test_notify_endpoint_accepts_legacy_payload_and_plays_voice(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_voice.server as server

    seen: dict[str, Any] = {}
    monkeypatch.setenv("AGENT_VOICE_MUTE_STATE", str(tmp_path / "mute.json"))
    monkeypatch.setenv("AGENT_VOICE_PRONUNCIATIONS_PATH", str(tmp_path / "missing-pronunciations.json"))
    monkeypatch.delenv("AGENT_VOICE_MUTED", raising=False)
    server._notify_request_counts.clear()
    monkeypatch.setattr(server, "_display_desktop_notification", lambda title, message: seen.setdefault("desktop", (title, message)) or True)
    monkeypatch.setattr(server, "_play_audio_bytes", lambda audio: seen.setdefault("played", audio))

    def fake_generation(*_args: Any, **kwargs: Any) -> bytes:
        seen["generation"] = kwargs
        return b"RIFFfakeWAVEfmt "

    monkeypatch.setattr(server, "generate_audio", fake_generation)
    client = TestClient(locate_fastapi_app())

    response = client.post(
        "/notify",
        json={
            "title": "PAI **Done**",
            "message": "PAI finished `task`;\n\ncost is $5 | grep; see foo/../bar.",
            "voice_id": "cool_street_deadpan",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["voice_played"] is True
    assert data["voice"] == "cool_street_deadpan"
    assert seen["desktop"] == ("PAI Done", "PAI finished task; cost is $5 | grep; see foo/../bar.")
    assert seen["generation"]["text"] == "PAI finished task;\n\ncost is $5 | grep; see foo/../bar."
    assert seen["generation"]["instruct"] == server.VOICE_DESIGNS["cool_street_deadpan"]
    assert seen["played"] == b"RIFFfakeWAVEfmt "


def test_notify_endpoint_falls_back_from_old_voice_ids(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_voice.server as server

    # The built-in default, not whatever default-voice this machine has installed.
    monkeypatch.setenv("AGENT_VOICE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("AGENT_VOICE_DEFAULT_VOICE", raising=False)
    seen: dict[str, Any] = {}
    monkeypatch.setenv("AGENT_VOICE_MUTE_STATE", str(tmp_path / "mute.json"))
    monkeypatch.delenv("AGENT_VOICE_MUTED", raising=False)
    server._notify_request_counts.clear()
    monkeypatch.setattr(server, "_display_desktop_notification", lambda *_args: True)
    monkeypatch.setattr(server, "_play_audio_bytes", lambda _audio: None)

    def fake_generation(*_args: Any, **kwargs: Any) -> bytes:
        seen.update(kwargs)
        return b"RIFFfakeWAVEfmt "

    monkeypatch.setattr(server, "generate_audio", fake_generation)
    client = TestClient(locate_fastapi_app())

    response = client.post(
        "/notify",
        json={"message": "fallback test", "voice_id": "fTtv3eikoepIosk8dTZ5"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["voice"] == "chesapeake_balanced"
    assert data["voice_fallback"] is True
    assert seen["instruct"] == server.VOICE_DESIGNS["chesapeake_balanced"]


def test_notify_endpoint_respects_master_mute(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_voice.server as server

    monkeypatch.setenv("AGENT_VOICE_MUTE_STATE", str(tmp_path / "mute.json"))
    monkeypatch.delenv("AGENT_VOICE_MUTED", raising=False)
    server._notify_request_counts.clear()
    server.mute_state.set_muted(True, source="test")
    monkeypatch.setattr(server, "_display_desktop_notification", lambda *_args: True)
    monkeypatch.setattr(server, "generate_audio", lambda *_args, **_kwargs: pytest.fail("muted notify must not generate"))
    monkeypatch.setattr(server, "_play_audio_bytes", lambda _audio: pytest.fail("muted notify must not play"))
    client = TestClient(locate_fastapi_app())

    response = client.post("/notify", json={"message": "desktop only while muted"})

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["muted"] is True
    assert data["voice_played"] is False


def test_notify_endpoint_applies_agent_voice_pronunciations(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_voice.server as server

    seen: dict[str, Any] = {}
    state_dir = tmp_path / ".agent-voice"
    state_dir.mkdir()
    (state_dir / "pronunciations.json").write_text(
        json.dumps(
            {
                "replacements": [
                    {"term": "PAI", "phonetic": "pie"},
                    {"term": "ISC", "phonetic": "I S C"},
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AGENT_VOICE_HOME", str(state_dir))
    monkeypatch.setenv("AGENT_VOICE_MUTE_STATE", str(tmp_path / "mute.json"))
    monkeypatch.delenv("AGENT_VOICE_MUTED", raising=False)
    server._notify_request_counts.clear()
    monkeypatch.setattr(server, "_display_desktop_notification", lambda *_args: True)
    monkeypatch.setattr(server, "_play_audio_bytes", lambda _audio: None)

    def fake_generation(*_args: Any, **kwargs: Any) -> bytes:
        seen.update(kwargs)
        return b"RIFFfakeWAVEfmt "

    monkeypatch.setattr(server, "generate_audio", fake_generation)
    client = TestClient(locate_fastapi_app())

    response = client.post("/pai", json={"message": "PAI joined ISC"})

    assert response.status_code == 200
    assert response.json()["status"] == "success"
    assert seen["text"] == "pie joined I S C"


def test_notify_pronunciations_default_to_agent_voice_home(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_voice.server as server

    state_dir = tmp_path / ".agent-voice"
    monkeypatch.setenv("AGENT_VOICE_HOME", str(state_dir))
    monkeypatch.delenv("AGENT_VOICE_PRONUNCIATIONS_PATH", raising=False)

    assert server._notify_pronunciations_path() == state_dir / "pronunciations.json"


def test_notify_cors_allows_loopback_origins_with_ports(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_voice.server as server

    monkeypatch.setenv("AGENT_VOICE_MUTE_STATE", str(tmp_path / "mute.json"))
    monkeypatch.delenv("AGENT_VOICE_MUTED", raising=False)
    server._notify_request_counts.clear()
    monkeypatch.setattr(server, "_display_desktop_notification", lambda *_args: True)
    client = TestClient(locate_fastapi_app())

    response = client.options(
        "/notify",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
    )

    assert response.status_code == 204
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert response.headers["vary"] == "Origin"


def test_notify_rate_limit_prunes_expired_clients() -> None:
    import agent_voice.server as server

    server._notify_request_counts.clear()
    server._notify_request_counts["expired"] = (1, 0.0)

    assert server._notify_rate_limited("active") is False
    assert "expired" not in server._notify_request_counts
    assert "active" in server._notify_request_counts


def test_notify_rate_limit_ignores_xff_without_trust_opt_in(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_voice.server as server

    monkeypatch.setenv("AGENT_VOICE_MUTE_STATE", str(tmp_path / "mute.json"))
    monkeypatch.delenv("AGENT_VOICE_NOTIFY_TRUST_XFF", raising=False)
    monkeypatch.setattr(server, "NOTIFY_RATE_LIMIT", 1)
    server._notify_request_counts.clear()
    monkeypatch.setattr(server, "_display_desktop_notification", lambda *_args: True)
    client = TestClient(locate_fastapi_app())

    first = client.post(
        "/notify",
        json={"message": "first", "voice_enabled": False},
        headers={"X-Forwarded-For": "198.51.100.1"},
    )
    second = client.post(
        "/notify",
        json={"message": "second", "voice_enabled": False},
        headers={"X-Forwarded-For": "198.51.100.2"},
    )

    assert first.status_code == 200
    assert second.status_code == 429


def test_notify_rate_limit_bounds_trusted_xff_clients(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_voice.server as server

    monkeypatch.setenv("AGENT_VOICE_MUTE_STATE", str(tmp_path / "mute.json"))
    monkeypatch.setenv("AGENT_VOICE_NOTIFY_TRUST_XFF", "1")
    monkeypatch.setattr(server, "NOTIFY_RATE_CLIENT_LIMIT", 1)
    server._notify_request_counts.clear()
    monkeypatch.setattr(server, "_display_desktop_notification", lambda *_args: True)
    client = TestClient(locate_fastapi_app())

    first = client.post(
        "/notify",
        json={"message": "first", "voice_enabled": False},
        headers={"X-Forwarded-For": "198.51.100.1"},
    )
    second = client.post(
        "/notify",
        json={"message": "second", "voice_enabled": False},
        headers={"X-Forwarded-For": "198.51.100.2"},
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert set(server._notify_request_counts) == {"198.51.100.2"}


def test_notify_rate_limit_falls_back_for_malformed_trusted_xff(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_voice.server as server

    monkeypatch.setenv("AGENT_VOICE_MUTE_STATE", str(tmp_path / "mute.json"))
    monkeypatch.setenv("AGENT_VOICE_NOTIFY_TRUST_XFF", "1")
    monkeypatch.setattr(server, "NOTIFY_RATE_LIMIT", 1)
    server._notify_request_counts.clear()
    monkeypatch.setattr(server, "_display_desktop_notification", lambda *_args: True)
    client = TestClient(locate_fastapi_app())

    first = client.post(
        "/notify",
        json={"message": "first", "voice_enabled": False},
        headers={"X-Forwarded-For": "not-an-ip"},
    )
    second = client.post(
        "/notify",
        json={"message": "second", "voice_enabled": False},
        headers={"X-Forwarded-For": "also-not-an-ip"},
    )

    assert first.status_code == 200
    assert second.status_code == 429


def test_notify_health_reports_compatibility_state_without_generation(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_voice.server as server

    monkeypatch.setenv("AGENT_VOICE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("AGENT_VOICE_DEFAULT_VOICE", raising=False)

    server._notify_request_counts.clear()
    monkeypatch.setattr(server, "generate_audio", lambda *_args, **_kwargs: pytest.fail("health must not generate"))
    client = TestClient(locate_fastapi_app())

    response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["voice_system"] == "agent-voice"
    assert data["default_voice"] == "chesapeake_balanced"
    assert set(data["known_voices"]) == PUBLIC_VOICES
    assert data["speak_spool_enabled"] is True
    assert data["speak_spool_path"]


def test_speak_spool_uses_existing_notification_audio_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import agent_voice.server as server

    played: list[dict[str, str | None]] = []
    spool = tmp_path / "spool"
    spool.mkdir()
    request_path = spool / "request.json"
    request_path.write_text(
        json.dumps({"message": "hello from spool", "voice_id": "chesapeake_balanced_female", "language": "English"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("AGENT_VOICE_SPOOL_DIR", str(spool))
    monkeypatch.setattr(server.mute_state, "is_muted", lambda: False)
    monkeypatch.setattr(
        server,
        "_generate_and_play_notification_audio",
        lambda **kwargs: played.append(kwargs),
    )

    server._drain_speak_spool_once()

    assert played == [
        {
            "text": "hello from spool",
            "voice": "chesapeake_balanced_female",
            "instruct": None,
            "language": "English",
        }
    ]
    assert not request_path.exists()


def test_lifespan_starts_and_stops_speak_spool_worker_across_restarts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import agent_voice.server as server

    monkeypatch.setenv("AGENT_VOICE_SPOOL_DIR", str(tmp_path / "spool"))
    monkeypatch.setattr(server, "_drain_speak_spool_once", lambda: None)

    for _ in range(2):
        with TestClient(server.app):
            thread = server._speak_spool_thread
            assert thread is not None and thread.is_alive()
            assert not server._speak_spool_stop.is_set()
        assert server._speak_spool_stop.is_set()
        assert not thread.is_alive()


@pytest.mark.parametrize("exceptional_shutdown", [False, True])
def test_lifespan_refuses_restart_until_timed_out_spool_worker_exits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, exceptional_shutdown: bool
) -> None:
    import agent_voice.server as server

    entered = threading.Event()
    release = threading.Event()
    stop = threading.Event()
    drains: list[None] = []
    normal_join_seconds = server.SPEAK_SPOOL_STOP_JOIN_SECONDS

    def blocked_drain() -> None:
        drains.append(None)
        entered.set()
        assert release.wait(5), "test did not release its synthetic drain"

    monkeypatch.setenv("AGENT_VOICE_SPOOL_DIR", str(tmp_path / "spool"))
    monkeypatch.setenv("AGENT_VOICE_SPEAK_SPOOL_ENABLED", "1")
    monkeypatch.setattr(server, "_speak_spool_stop", stop)
    monkeypatch.setattr(server, "_speak_spool_thread", None)
    monkeypatch.setattr(server, "SPEAK_SPOOL_POLL_SECONDS", 0.001)
    monkeypatch.setattr(server, "SPEAK_SPOOL_STOP_JOIN_SECONDS", 0.01)
    monkeypatch.setattr(server, "_drain_speak_spool_once", blocked_drain)
    worker = None
    try:
        try:
            with TestClient(server.app):
                worker = server._speak_spool_thread
                assert worker is not None and entered.wait(2)
                join = worker.join
                timeouts: list[float | None] = []

                def record_join(timeout: float | None = None) -> None:
                    timeouts.append(timeout)
                    join(timeout=timeout)

                monkeypatch.setattr(worker, "join", record_join)
                if exceptional_shutdown:
                    raise ValueError("synthetic lifespan failure")
        except ValueError as exc:
            assert exceptional_shutdown and str(exc) == "synthetic lifespan failure"

        assert timeouts == [0.01]
        assert worker.is_alive() and stop.is_set()
        for _ in range(2):
            with pytest.raises(RuntimeError, match="spool worker is still stopping"):
                with TestClient(server.app):
                    pytest.fail("startup must not succeed without a usable spool worker")
            assert server._speak_spool_thread is worker
            assert stop.is_set() and worker.is_alive()
            assert len(drains) == 1  # no competing worker, no resumed drain

        release.set()
        join(timeout=2)
        assert not worker.is_alive()
        monkeypatch.setattr(server, "SPEAK_SPOOL_STOP_JOIN_SECONDS", normal_join_seconds)
        for _ in range(2):
            with TestClient(server.app):
                replacement = server._speak_spool_thread
                assert replacement is not worker and replacement.is_alive()
                assert not stop.is_set()
                server._start_speak_spool_worker()  # active startup remains idempotent
                assert server._speak_spool_thread is replacement
            assert stop.is_set() and not replacement.is_alive()
    finally:
        release.set()
        stop.set()
        if worker is not None:
            worker.join(timeout=2)
        current = server._speak_spool_thread
        if current is not None and current is not worker:
            current.join(timeout=2)


def test_speak_spool_scan_errors_do_not_escape(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import agent_voice.server as server

    spool = tmp_path / "spool"
    original_glob = Path.glob

    def failing_glob(path: Path, pattern: str) -> Any:
        if path == spool and pattern == "*.json":
            raise OSError("too many open files in system")
        return original_glob(path, pattern)

    monkeypatch.setenv("AGENT_VOICE_SPOOL_DIR", str(spool))
    monkeypatch.setattr(Path, "glob", failing_glob)

    server._drain_speak_spool_once()

    captured = capsys.readouterr()
    assert "Speech spool unavailable" in captured.err
    assert "too many open files in system" in captured.err


def test_speech_returns_silence_without_generation_when_muted(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_voice.server as server

    monkeypatch.setenv("AGENT_VOICE_MUTE_STATE", str(tmp_path / "mute.json"))
    monkeypatch.delenv("AGENT_VOICE_MUTED", raising=False)
    server.mute_state.set_muted(True, source="test")

    def fail_if_generated(*_args: Any, **_kwargs: Any) -> bytes:
        raise AssertionError("muted speech must not generate model audio")

    monkeypatch.setattr(server, "generate_audio", fail_if_generated)
    client = TestClient(locate_fastapi_app())

    response = client.post(
        "/v1/audio/speech",
        json={"input": "hello", "voice": "not_a_public_voice", "response_format": "wav"},
    )

    assert response.status_code == 200
    assert response.headers["x-agent-voice-muted"] == "true"
    with wave.open(io.BytesIO(response.content), "rb") as wav:
        assert wav.getnframes() > 0
        assert wav.getframerate() == 24000


def test_speech_rejects_unknown_voice_without_instruct() -> None:
    client = TestClient(locate_fastapi_app())

    response = client.post(
        "/v1/audio/speech",
        json={"input": "hello", "voice": "not_a_public_voice", "response_format": "wav"},
    )

    assert response.status_code == 400


def test_speech_rejects_whitespace_only_input() -> None:
    client = TestClient(locate_fastapi_app())

    response = client.post(
        "/v1/audio/speech",
        json={"input": "   ", "voice": "cool_street_deadpan", "response_format": "wav"},
    )

    assert response.status_code == 400


def test_speech_accepts_custom_voice_when_instruct_is_provided(monkeypatch: pytest.MonkeyPatch) -> None:
    app = locate_fastapi_app()

    def fake_generation(*_args: Any, **_kwargs: Any) -> bytes:
        return b"RIFFfakeWAVEfmt "

    patch_generation(monkeypatch, app, fake_generation)
    client = TestClient(app)

    response = client.post(
        "/v1/audio/speech",
        json={
            "input": "hello",
            "voice": "custom_contract_voice",
            "instruct": "Speak warmly and clearly.",
            "response_format": "wav",
        },
    )

    assert response.status_code != 400


def test_speech_accepts_long_input_without_character_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    app = locate_fastapi_app()

    def fake_generation(*_args: Any, **_kwargs: Any) -> bytes:
        return b"RIFFfakeWAVEfmt "

    patch_generation(monkeypatch, app, fake_generation)
    client = TestClient(app)

    response = client.post(
        "/v1/audio/speech",
        json={"input": "long agent summary. " * 500, "voice": "cool_street_deadpan", "response_format": "wav"},
    )

    assert response.status_code == 200


def test_speech_accepts_hermes_mp3_response_format(monkeypatch: pytest.MonkeyPatch) -> None:
    app = locate_fastapi_app()
    seen: dict[str, Any] = {}

    def fake_generation(*_args: Any, **kwargs: Any) -> bytes:
        seen.update(kwargs)
        return b"ID3fake-mp3"

    patch_generation(monkeypatch, app, fake_generation)
    client = TestClient(app)

    response = client.post(
        "/v1/audio/speech",
        json={"input": "hello", "voice": "cool_street_deadpan", "response_format": "mp3"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/mpeg")
    assert response.content == b"ID3fake-mp3"
    assert seen["response_format"] == "mp3"


def test_speech_reports_generation_phase_timing_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    app = locate_fastapi_app()

    def fake_generation(*_args: Any, **kwargs: Any) -> bytes:
        metrics = kwargs["metrics"]
        metrics.model_seconds = 0.001
        metrics.queue_seconds = 0.002
        metrics.synthesis_seconds = 0.003
        metrics.encode_seconds = 0.004
        metrics.audio_seconds = 1.25
        metrics.segment_count = 1
        return b"RIFFfakeWAVEfmt "

    patch_generation(monkeypatch, app, fake_generation)
    response = TestClient(app).post(
        "/v1/audio/speech",
        json={"input": "hello", "voice": "cool_street_deadpan", "response_format": "wav"},
    )

    assert response.status_code == 200
    assert response.headers["x-agent-voice-audio-seconds"] == "1.250"
    assert response.headers["x-agent-voice-segments"] == "1"
    assert response.headers["server-timing"] == (
        "model;dur=1.0, queue;dur=2.0, synthesis;dur=3.0, encode;dur=4.0"
    )


def test_speech_accepts_hermes_opus_response_format(monkeypatch: pytest.MonkeyPatch) -> None:
    app = locate_fastapi_app()

    def fake_generation(*_args: Any, **_kwargs: Any) -> bytes:
        return b"OggSfake-opus"

    patch_generation(monkeypatch, app, fake_generation)
    client = TestClient(app)

    response = client.post(
        "/v1/audio/speech",
        json={"input": "hello", "voice": "cool_street_deadpan", "response_format": "opus"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/ogg")
    assert response.content == b"OggSfake-opus"


def test_generate_audio_transcodes_mp3_with_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    seen: dict[str, Any] = {}

    class FakeResult:
        audio = [0.1] * 48000
        sample_rate = 24000
        token_count = 100

    class FakeModel:
        def generate_voice_design(self, **kwargs: Any) -> list[FakeResult]:
            seen.update(kwargs)
            return [FakeResult()]

    def fake_convert(wav_bytes: bytes, response_format: str) -> bytes:
        assert wav_bytes.startswith(b"RIFF")
        assert response_format == "mp3"
        return b"ID3transcoded"

    monkeypatch.setattr(server, "get_tts_model", lambda: FakeModel())
    monkeypatch.setattr(server, "_convert_wav_bytes", fake_convert)

    audio = server.generate_audio(
        text="short mp3 transcode test",
        instruct="clear voice",
        language="English",
        response_format="mp3",
        max_tokens=123,
    )

    assert audio == b"ID3transcoded"
    assert seen["max_tokens"] == 123


def test_speech_returns_503_when_ffmpeg_is_missing_for_mp3(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    class FakeResult:
        audio = [0.0] * 2400
        sample_rate = 24000
        token_count = 100

    class FakeModel:
        def generate_voice_design(self, **_kwargs: Any) -> list[FakeResult]:
            return [FakeResult()]

    monkeypatch.setattr(server, "get_tts_model", lambda: FakeModel())
    monkeypatch.setattr(server.shutil, "which", lambda _name: None)
    client = TestClient(locate_fastapi_app())

    response = client.post(
        "/v1/audio/speech",
        json={"input": "hello", "voice": "cool_street_deadpan", "response_format": "mp3"},
    )

    assert response.status_code == 503
    assert "ffmpeg is required" in response.text


def test_generate_audio_uses_configured_tts_token_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    seen: dict[str, Any] = {}

    class FakeResult:
        audio = [0.1] * 48000
        sample_rate = 24000
        token_count = 100

    class FakeModel:
        def generate_voice_design(self, **kwargs: Any) -> list[FakeResult]:
            seen.update(kwargs)
            return [FakeResult()]

    monkeypatch.setattr(server, "get_tts_model", lambda: FakeModel())

    audio = server.generate_audio(
        text="short token budget test",
        instruct="clear voice",
        language="English",
        response_format="wav",
        max_tokens=32123,
    )

    assert audio.startswith(b"RIFF")
    assert seen["max_tokens"] == 32123


def test_generate_audio_serializes_shared_tts_model(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    state = {"active": False, "overlap": False, "calls": 0}
    guard = threading.Lock()
    start = threading.Barrier(2)

    class FakeResult:
        audio = [0.0] * 2400
        sample_rate = 24000
        token_count = 100

    class FakeModel:
        def generate_voice_design(self, **_kwargs: Any) -> list[FakeResult]:
            with guard:
                if state["active"]:
                    state["overlap"] = True
                state["active"] = True
                state["calls"] += 1
            try:
                time.sleep(0.05)
                return [FakeResult()]
            finally:
                with guard:
                    state["active"] = False

    monkeypatch.setattr(server, "get_tts_model", lambda: FakeModel())

    def worker(text: str) -> bytes:
        start.wait(timeout=2)
        return server.generate_audio(
            text=text,
            instruct="clear voice",
            language="English",
            response_format="wav",
            max_tokens=123,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(worker, "first serialized request"),
            pool.submit(worker, "second serialized request"),
        ]
        results = [future.result(timeout=5) for future in futures]

    assert all(result.startswith(b"RIFF") for result in results)
    assert state["calls"] == 2
    assert state["overlap"] is False


def test_generate_audio_starts_and_cancels_external_tts_watchdog(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    events: list[tuple[str, Any]] = []
    read_fds: list[int] = []

    class FakeProcess:
        def __init__(self) -> None:
            self.terminated = False

        def poll(self) -> int | None:
            return None if not self.terminated else 0

        def terminate(self) -> None:
            self.terminated = True
            events.append(("terminate", None))

        def wait(self, timeout: float | None = None) -> int:
            events.append(("wait", timeout))
            return 0

        def kill(self) -> None:
            events.append(("kill", None))

    def fake_popen(args: list[str], **kwargs: Any) -> FakeProcess:
        read_fd = int(args[5])
        read_fds.append(read_fd)
        events.append(("popen_timeout", args[4]))
        events.append(("popen_read_fd_open", os.fstat(read_fd).st_mode > 0))
        events.append(("popen_kill_grace", args[6]))
        events.append(("popen_words", args[7]))
        events.append(("pass_fds", kwargs["pass_fds"]))
        events.append(("start_new_session", kwargs["start_new_session"]))
        return FakeProcess()

    class FakeResult:
        audio = server.np.full(24000 * 3, 0.1, dtype=server.np.float32)
        sample_rate = 24000
        token_count = 100

    class FakeModel:
        def generate_voice_design(self, **_kwargs: Any) -> list[FakeResult]:
            return [FakeResult()]

    monkeypatch.setattr(server, "TTS_WATCHDOG_SECONDS", 12.5, raising=False)
    monkeypatch.setattr(server, "TTS_WATCHDOG_EXIT_CODE", 75, raising=False)
    monkeypatch.setattr(server.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(server, "get_tts_model", lambda: FakeModel())

    audio = server.generate_audio(
        text="Watchdog should cover normal generation",
        instruct="clear voice",
        language="English",
        response_format="wav",
        max_tokens=123,
    )

    assert audio.startswith(b"RIFF")
    assert read_fds
    with pytest.raises(OSError):
        os.fstat(read_fds[0])
    assert events == [
        ("popen_timeout", "12.5"),
        ("popen_read_fd_open", True),
        ("popen_kill_grace", "5.0"),
        ("popen_words", "5"),
        ("pass_fds", (read_fds[0],)),
        ("start_new_session", True),
        ("terminate", None),
        ("wait", 1),
    ]


def test_tts_watchdog_process_terminates_stuck_child(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    read_fd, write_fd = os.pipe()
    try:
        os.set_inheritable(read_fd, True)
        monkeypatch.setattr(server, "TTS_WATCHDOG_SECONDS", 0.1)
        monkeypatch.setattr(server, "TTS_WATCHDOG_KILL_GRACE_SECONDS", 0.1)

        watchdog = server._start_tts_watchdog_process(read_fd, "stuck child", pid=victim.pid)
        os.close(read_fd)
        read_fd = -1

        watchdog.wait(timeout=3)
        assert victim.wait(timeout=3) != 0
    finally:
        for fd in (read_fd, write_fd):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if victim.poll() is None:
            victim.terminate()
            victim.wait(timeout=3)


def test_generate_audio_retries_suspiciously_short_status_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    calls = 0
    sample_rate = 24000

    class FakeResult:
        sample_rate = 24000
        token_count = 100

        def __init__(self, audio: Any) -> None:
            self.audio = audio

    class FakeModel:
        def generate_voice_design(self, **_kwargs: Any) -> list[FakeResult]:
            nonlocal calls
            calls += 1
            if calls == 1:
                return [FakeResult(server.np.zeros(1200, dtype=server.np.float32))]
            return [FakeResult(server.np.full(sample_rate * 2, 0.1, dtype=server.np.float32))]

    monkeypatch.setattr(server, "get_tts_model", lambda: FakeModel())

    audio = server.generate_audio(
        text="Short status should finish cleanly",
        instruct="clear voice",
        language="English",
        response_format="wav",
        max_tokens=123,
    )

    assert audio.startswith(b"RIFF")
    assert calls == 2


def test_audio_speech_returns_502_after_suspiciously_short_retry_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    app = locate_fastapi_app()
    import agent_voice.server as server

    calls = 0
    sample_rate = 24000

    class FakeResult:
        sample_rate = 24000
        token_count = 100

        def __init__(self, audio: Any) -> None:
            self.audio = audio

    class FakeModel:
        def generate_voice_design(self, **_kwargs: Any) -> list[FakeResult]:
            nonlocal calls
            calls += 1
            return [FakeResult(server.np.zeros(sample_rate // 2, dtype=server.np.float32))]

    monkeypatch.setattr(server, "get_tts_model", lambda: FakeModel())
    client = TestClient(app)

    response = client.post(
        "/v1/audio/speech",
        json={"input": "This status should not play a clipped half second output", "voice": "cool_street_deadpan"},
    )

    assert response.status_code == 502
    assert "suspiciously short audio" in response.json()["detail"]
    assert calls == 2


def test_generate_audio_retries_suspiciously_long_status_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    calls = 0
    sample_rate = 24000

    class FakeResult:
        sample_rate = 24000
        token_count = 100

        def __init__(self, audio: Any) -> None:
            self.audio = audio

    class FakeModel:
        def generate_voice_design(self, **_kwargs: Any) -> list[FakeResult]:
            nonlocal calls
            calls += 1
            if calls == 1:
                return [FakeResult(server.np.full(sample_rate * 181, 0.1, dtype=server.np.float32))]
            return [FakeResult(server.np.full(sample_rate * 5, 0.1, dtype=server.np.float32))]

    monkeypatch.setattr(server, "get_tts_model", lambda: FakeModel())
    monkeypatch.setattr(server, "TTS_MAX_OUTPUT_SECONDS", 180.0)

    audio = server.generate_audio(
        text="Short status should never produce several minutes of audio",
        instruct="clear voice",
        language="English",
        response_format="wav",
        max_tokens=123,
    )

    with wave.open(io.BytesIO(audio), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()

    assert calls == 2
    assert duration == pytest.approx(5.0)


def test_audio_speech_returns_502_after_suspiciously_long_retry_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    app = locate_fastapi_app()
    import agent_voice.server as server

    calls = 0
    sample_rate = 24000

    class FakeResult:
        sample_rate = 24000
        token_count = 100

        def __init__(self, audio: Any) -> None:
            self.audio = audio

    class FakeModel:
        def generate_voice_design(self, **_kwargs: Any) -> list[FakeResult]:
            nonlocal calls
            calls += 1
            return [FakeResult(server.np.full(sample_rate * 181, 0.1, dtype=server.np.float32))]

    monkeypatch.setattr(server, "get_tts_model", lambda: FakeModel())
    monkeypatch.setattr(server, "TTS_MAX_OUTPUT_SECONDS", 180.0)
    client = TestClient(app)

    response = client.post(
        "/v1/audio/speech",
        json={"input": "Short status should not run for minutes", "voice": "cool_street_deadpan"},
    )

    assert response.status_code == 502
    assert "suspiciously long audio" in response.json()["detail"]
    assert calls == 2


def test_generate_audio_segment_once_stops_streaming_past_reasonable_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_voice.server as server

    yielded = 0
    seen: dict[str, Any] = {}
    sample_rate = 24000

    class FakeResult:
        sample_rate = 24000
        token_count = 100

        def __init__(self) -> None:
            self.audio = server.np.full(sample_rate, 0.1, dtype=server.np.float32)

    class FakeModel:
        def generate_voice_design(self, **kwargs: Any) -> Any:
            nonlocal yielded
            seen.update(kwargs)
            for _ in range(5):
                yielded += 1
                yield FakeResult()

    monkeypatch.setattr(server, "TTS_MAX_OUTPUT_SECONDS", 1.5)

    audio, returned_sample_rate, token_count = server._generate_audio_segment_once(
        model=FakeModel(),
        text="Short status should not run forever",
        instruct="clear voice",
        language="English",
        max_tokens=999,
        attempt=0,
        seed=123,
    )

    assert returned_sample_rate == sample_rate
    assert yielded == 2
    assert token_count == 200
    assert audio.size / returned_sample_rate == pytest.approx(2.0)
    assert seen["stream"] is True
    assert seen["streaming_interval"] == server.TTS_STREAMING_INTERVAL_SECONDS


def test_generate_audio_uses_stable_sampling_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    seen: list[dict[str, Any]] = []

    class FakeResult:
        audio = server.np.full(24000 * 3, 0.1, dtype=server.np.float32)
        sample_rate = 24000
        token_count = 100

    class FakeModel:
        def generate_voice_design(self, **kwargs: Any) -> list[FakeResult]:
            seen.append(kwargs)
            return [FakeResult()]

    monkeypatch.setattr(server, "get_tts_model", lambda: FakeModel())

    audio = server.generate_audio(
        text="Stable sampling should avoid noisy voice outliers",
        instruct="clear voice",
        language="English",
        response_format="wav",
        max_tokens=123,
    )

    assert audio.startswith(b"RIFF")
    assert seen[0]["temperature"] == server.TTS_TEMPERATURE
    assert seen[0]["top_p"] == server.TTS_TOP_P
    assert seen[0]["repetition_penalty"] == server.TTS_REPETITION_PENALTY
    assert seen[0]["stream"] is True


def test_generate_audio_uses_more_conservative_retry_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    seen: list[dict[str, Any]] = []
    seeds: list[int] = []

    class FakeResult:
        sample_rate = 24000
        token_count = 100

        def __init__(self, audio: Any) -> None:
            self.audio = audio

    class FakeModel:
        def generate_voice_design(self, **kwargs: Any) -> list[FakeResult]:
            seen.append(kwargs)
            if len(seen) == 1:
                return [FakeResult(server.np.zeros(2400, dtype=server.np.float32))]
            return [FakeResult(server.np.full(24000 * 3, 0.1, dtype=server.np.float32))]

    monkeypatch.setattr(server, "get_tts_model", lambda: FakeModel())
    monkeypatch.setattr(server, "_seed_tts_generation", seeds.append)

    audio = server.generate_audio(
        text="Retry sampling should reduce noisy collapsed output",
        instruct="clear voice",
        language="English",
        response_format="wav",
        max_tokens=123,
    )

    assert audio.startswith(b"RIFF")
    assert len(seen) == 2
    assert seen[1]["temperature"] == server.TTS_RETRY_TEMPERATURE
    assert seen[1]["top_p"] == server.TTS_RETRY_TOP_P
    assert seen[1]["repetition_penalty"] == server.TTS_RETRY_REPETITION_PENALTY
    assert seeds == [seeds[0], seeds[0]]


def test_encode_audio_sanitizes_and_limits_peak() -> None:
    import agent_voice.server as server

    samples = server.np.array(
        [0.0, 2.0, -2.0, server.np.nan, server.np.inf, -server.np.inf],
        dtype=server.np.float32,
    )

    encoded = server._encode_audio(samples, 24000, "wav")
    decoded, sample_rate = server.sf.read(io.BytesIO(encoded), dtype="float32")

    assert sample_rate == 24000
    assert server.np.isfinite(decoded).all()
    assert float(server.np.max(server.np.abs(decoded))) <= server.TTS_PEAK_LIMIT + 1 / 32768


def test_generate_audio_retries_speech_followed_by_silence(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    calls = 0
    sample_rate = 24000

    class FakeResult:
        sample_rate = 24000
        token_count = 100

        def __init__(self, audio: Any) -> None:
            self.audio = audio

    class FakeModel:
        def generate_voice_design(self, **_kwargs: Any) -> list[FakeResult]:
            nonlocal calls
            calls += 1
            if calls == 1:
                clipped = server.np.concatenate(
                    [
                        server.np.full(sample_rate, 0.1, dtype=server.np.float32),
                        server.np.zeros(sample_rate * 10, dtype=server.np.float32),
                    ]
                )
                return [FakeResult(clipped)]
            complete = server.np.full(sample_rate * 5, 0.1, dtype=server.np.float32)
            return [FakeResult(complete)]

    monkeypatch.setattr(server, "get_tts_model", lambda: FakeModel())

    audio = server.generate_audio(
        text="This status sentence should not stop speaking after the first clause.",
        instruct="clear voice",
        language="English",
        response_format="wav",
        max_tokens=123,
    )

    with wave.open(io.BytesIO(audio), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()

    assert calls == 2
    assert duration == pytest.approx(5.0)


def test_generate_audio_retries_interrupted_speech_with_late_blip(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    calls = 0
    sample_rate = 24000

    class FakeResult:
        sample_rate = 24000
        token_count = 100

        def __init__(self, audio: Any) -> None:
            self.audio = audio

    class FakeModel:
        def generate_voice_design(self, **_kwargs: Any) -> list[FakeResult]:
            nonlocal calls
            calls += 1
            if calls == 1:
                interrupted = server.np.concatenate(
                    [
                        server.np.full(sample_rate // 2, 0.1, dtype=server.np.float32),
                        server.np.zeros(sample_rate * 8, dtype=server.np.float32),
                        server.np.full(sample_rate // 2, 0.1, dtype=server.np.float32),
                    ]
                )
                return [FakeResult(interrupted)]
            complete = server.np.full(sample_rate * 5, 0.1, dtype=server.np.float32)
            return [FakeResult(complete)]

    monkeypatch.setattr(server, "get_tts_model", lambda: FakeModel())

    audio = server.generate_audio(
        text="This status sentence should not be counted as complete by a late audio blip.",
        instruct="clear voice",
        language="English",
        response_format="wav",
        max_tokens=123,
    )

    with wave.open(io.BytesIO(audio), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()

    assert calls == 2
    assert duration == pytest.approx(5.0)


def test_split_speech_text_bounds_single_long_word() -> None:
    import agent_voice.server as server

    segments = server._split_speech_text("x" * 2505, 1000)

    assert [len(segment) for segment in segments] == [1000, 1000, 505]


def test_split_speech_text_keeps_short_multi_sentence_text_together() -> None:
    import agent_voice.server as server

    segments = server._split_speech_text(
        "First sentence should synthesize alone. Second sentence should not inherit its noise tail.",
        1200,
    )

    assert segments == [
        "First sentence should synthesize alone. Second sentence should not inherit its noise tail.",
    ]


def test_generate_audio_uses_continuous_generation_for_short_multi_sentence_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_voice.server as server

    seen_texts: list[str] = []
    sample_rate = 24000

    class FakeResult:
        sample_rate = 24000
        token_count = 100

        def __init__(self, audio: Any) -> None:
            self.audio = audio

    class FakeModel:
        def generate_voice_design(self, **kwargs: Any) -> list[FakeResult]:
            seen_texts.append(kwargs["text"])
            return [FakeResult(server.np.full(sample_rate * 5, 0.1, dtype=server.np.float32))]

    text = "First sentence should stay in one voice. Second sentence should share that voice."
    monkeypatch.setattr(server, "get_tts_model", lambda: FakeModel())

    audio = server.generate_audio(
        text=text,
        instruct="clear voice",
        language="English",
        response_format="wav",
        max_tokens=123,
    )

    assert audio.startswith(b"RIFF")
    assert seen_texts == [text]


def test_generate_audio_rejects_continuous_collapse_without_sentence_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_voice.server as server

    seen_texts: list[str] = []
    sample_rate = 24000
    text = "First sentence should synthesize cleanly. Second sentence should also synthesize cleanly."

    class FakeResult:
        sample_rate = 24000
        token_count = 100

        def __init__(self, audio: Any) -> None:
            self.audio = audio

    class FakeModel:
        def generate_voice_design(self, **kwargs: Any) -> list[FakeResult]:
            seen_texts.append(kwargs["text"])
            if kwargs["text"] == text:
                collapsed = server.np.concatenate(
                    [
                        server.np.full(sample_rate // 2, 0.1, dtype=server.np.float32),
                        server.np.zeros(sample_rate * 10, dtype=server.np.float32),
                    ]
                )
                return [FakeResult(collapsed)]
            return [FakeResult(server.np.full(sample_rate * 2, 0.1, dtype=server.np.float32))]

    monkeypatch.setattr(server, "get_tts_model", lambda: FakeModel())
    monkeypatch.setattr(server, "TTS_GENERATION_ATTEMPTS", 2)

    with pytest.raises(server.SuspiciousTTSOutputError):
        server.generate_audio(
            text=text,
            instruct="clear voice",
            language="English",
            response_format="wav",
            max_tokens=123,
        )

    assert seen_texts == [text, text]


def test_generate_audio_resets_same_voice_seed_for_long_input_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent_voice.server as server

    seeds: list[int] = []
    seen_texts: list[str] = []

    class FakeResult:
        audio = server.np.full(24000 * 3, 0.1, dtype=server.np.float32)
        sample_rate = 24000
        token_count = 100

    class FakeModel:
        def generate_voice_design(self, **kwargs: Any) -> list[FakeResult]:
            seen_texts.append(kwargs["text"])
            return [FakeResult()]

    monkeypatch.setattr(server, "get_tts_model", lambda: FakeModel())
    monkeypatch.setattr(server, "_seed_tts_generation", seeds.append)
    monkeypatch.setattr(server, "TTS_MAX_SEGMENT_CHARS", 65)

    server.generate_audio(
        text=(
            "First long sentence stays in the selected speaker character. "
            "Second long sentence keeps the exact same speaker character."
        ),
        instruct="clear voice",
        language="English",
        response_format="wav",
        max_tokens=123,
    )

    assert len(seen_texts) == 2
    assert len(seeds) == 2
    assert seeds[0] == seeds[1]


def test_speech_rejects_unsupported_response_format() -> None:
    client = TestClient(locate_fastapi_app())

    response = client.post(
        "/v1/audio/speech",
        json={"input": "hello", "voice": "cool_street_deadpan", "response_format": "ogg"},
    )

    assert response.status_code == 400


def test_speech_returns_500_when_generation_produces_no_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    app = locate_fastapi_app()

    def no_audio(*_args: Any, **_kwargs: Any) -> bytes:
        return b""

    patch_generation(monkeypatch, app, no_audio)
    client = TestClient(app)

    response = client.post(
        "/v1/audio/speech",
        json={"input": "hello", "voice": "cool_street_deadpan", "response_format": "wav"},
    )

    assert response.status_code == 500


def test_transcription_rejects_unsupported_model_without_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    def fail_if_loaded(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("unsupported model must be rejected before model loading")

    monkeypatch.setattr(server, "get_stt_model", fail_if_loaded)
    client = TestClient(locate_fastapi_app())

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "not-a-supported-stt-model"},
        files={"file": ("sample.wav", b"RIFFfakeWAVEfmt ", "audio/wav")},
    )

    assert response.status_code == 400


@pytest.mark.parametrize("processor", ["upstream", None])
@pytest.mark.parametrize("override", [False, True])
def test_stt_loader_processor(
    monkeypatch: pytest.MonkeyPatch, processor: str | None, override: bool
) -> None:
    import sys
    import types

    import agent_voice.server as server

    processor_id = "custom/processor" if override else server.DEFAULT_STT_PROCESSOR_ID
    monkeypatch.setattr(server, "STT_PROCESSOR_ID", processor_id)

    class FakeModel:
        _processor = processor

    class FakeProcessor:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> str:
            assert override and model_id == "custom/processor"
            return "custom"

    fake_mlx_audio = types.ModuleType("mlx_audio")
    fake_stt = types.ModuleType("mlx_audio.stt")
    fake_utils = types.ModuleType("mlx_audio.stt.utils")
    fake_utils.load_model = lambda _model_id: FakeModel()
    fake_stt.utils = fake_utils
    fake_mlx_audio.stt = fake_stt
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.WhisperProcessor = FakeProcessor
    monkeypatch.setitem(sys.modules, "mlx_audio", fake_mlx_audio)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", fake_stt)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.delenv("AGENT_VOICE_DISABLE_MODEL_LOAD", raising=False)

    if processor is None and not override:
        with pytest.raises(RuntimeError, match="Failed to load Whisper processor"):
            server._load_stt_model()
    else:
        model = server._load_stt_model()
        assert model._processor == ("custom" if override else processor)


def test_known_loader_noise_is_suppressed(caplog: pytest.LogCaptureFixture) -> None:
    import agent_voice.server as server

    transformers_logger = logging.getLogger("transformers.configuration_utils")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with caplog.at_level(logging.WARNING, logger="transformers.configuration_utils"):
            with server._suppress_known_loader_noise():
                transformers_logger.warning(server._QWEN_TRANSFORMERS_CONFIG_WARNING + " Extra context.")
                transformers_logger.warning("unrelated transformers warning")
                warnings.warn_explicit(
                    "Could not load WhisperProcessor: missing preprocessor_config.json.",
                    UserWarning,
                    filename="whisper.py",
                    lineno=1,
                    module="mlx_audio.stt.models.whisper.whisper",
                )
                warnings.warn("unrelated user warning", UserWarning)

    assert server._QWEN_TRANSFORMERS_CONFIG_WARNING not in caplog.text
    assert "unrelated transformers warning" in caplog.text
    assert [str(warning.message) for warning in caught] == [
        "Could not load WhisperProcessor: missing preprocessor_config.json.",
        "unrelated user warning",
    ]


def test_huggingface_loader_noise_defaults_are_quiet() -> None:
    import agent_voice.server  # noqa: F401

    assert os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] == "1"
    assert os.environ["HF_HUB_DISABLE_XET"] == "1"


def test_stt_filter_drops_unsafe_decode_options_with_var_kwargs() -> None:
    import agent_voice.server as server

    class FakeWhisperLikeModel:
        def generate(self, audio: str, *, language: str | None = None, **decode_options: Any) -> str:
            return audio

    filtered = server._filter_generation_kwargs(
        FakeWhisperLikeModel(),
        {
            "language": "en",
            "chunk_duration": 30.0,
            "frame_threshold": 25,
            "prefill_step_size": 2048,
            "initial_prompt": "local context",
        },
    )

    assert filtered == {
        "language": "en",
        "chunk_duration": 30.0,
        "initial_prompt": "local context",
    }


def test_agent_voice_allow_remote_must_match_agent_voice_host(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    monkeypatch.setenv("AGENT_VOICE_HOST", "0.0.0.0")
    monkeypatch.delenv("AGENT_VOICE_ALLOW_REMOTE", raising=False)

    host, allow_remote = server._server_bind_config()

    assert host == "0.0.0.0"
    assert allow_remote is False


def test_transcription_returns_buffered_ndjson_from_mock_model(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    class FakeChunk:
        text = " final"
        start_time = 0.0
        end_time = 1.0
        is_final = True
        language = "en"

    class FakeSttModel:
        def generate(
            self,
            path: str,
            language: str | None = None,
            initial_prompt: str | None = None,
            **kwargs: Any,
        ) -> list[Any]:
            assert path.endswith(".wav")
            assert language == "en"
            assert initial_prompt == "legacy context"
            assert "verbose" not in kwargs
            assert "frame_threshold" not in kwargs
            assert "prefill_step_size" not in kwargs
            return [{"text": "hello agent", "language": language}, FakeChunk()]

    monkeypatch.setattr(server, "get_stt_model", lambda: FakeSttModel())
    client = TestClient(locate_fastapi_app())

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "mlx-community/whisper-large-v3-mlx",
            "language": "en",
            "context": "legacy context",
            "frame_threshold": "25",
            "prefill_step_size": "2048",
        },
        files={"file": ("sample.wav", b"RIFFfakeWAVEfmt ", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    lines = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["text"] == "hello agent"
    assert lines[0]["language"] == "en"
    assert lines[1]["text"] == " final"
    assert lines[1]["is_final"] is True


def test_transcription_rejects_short_model_alias_without_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    def fail_if_loaded(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("model aliases must be rejected before model loading")

    monkeypatch.setattr(server, "get_stt_model", fail_if_loaded)
    client = TestClient(locate_fastapi_app())

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "whisper-large-v3-mlx"},
        files={"file": ("sample.wav", b"RIFFfakeWAVEfmt ", "audio/wav")},
    )

    assert response.status_code == 400


def test_transcription_rejects_upload_one_byte_over_limit_without_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    def fail_if_loaded(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("oversized upload must be rejected before model loading")

    monkeypatch.setattr(server, "MAX_STT_UPLOAD_BYTES", 8)
    monkeypatch.setattr(server, "get_stt_model", fail_if_loaded)
    client = TestClient(locate_fastapi_app())

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "mlx-community/whisper-large-v3-mlx"},
        files={"file": ("sample.wav", b"012345678", "audio/wav")},
    )

    assert response.status_code == 413


def test_transcription_accepts_upload_at_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    class FakeSttModel:
        def generate(self, path: str, **_kwargs: Any) -> dict[str, str]:
            return {"text": "limit ok"}

    monkeypatch.setattr(server, "MAX_STT_UPLOAD_BYTES", 8)
    monkeypatch.setattr(server, "get_stt_model", lambda: FakeSttModel())
    client = TestClient(locate_fastapi_app())

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "mlx-community/whisper-large-v3-mlx"},
        files={"file": ("sample.wav", b"01234567", "audio/wav")},
    )

    assert response.status_code == 200
    lines = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert lines == [{"text": "limit ok"}]


def test_speech_accepts_retired_voice_name_as_its_public_replacement(monkeypatch: pytest.MonkeyPatch) -> None:
    app = locate_fastapi_app()
    seen: list[str] = []

    def fake_generation(*_args: Any, **kwargs: Any) -> bytes:
        seen.append(kwargs["instruct"])
        metrics = kwargs["metrics"]
        metrics.audio_seconds = 1.0
        metrics.segment_count = 1
        return b"RIFFfakeWAVEfmt "

    patch_generation(monkeypatch, app, fake_generation)
    client = TestClient(app)
    response = client.post(
        "/v1/audio/speech",
        json={"input": "hello", "voice": "cyberpunk_cool", "response_format": "wav"},
    )
    assert response.status_code == 200
    from agent_voice.voices import VOICE_DESIGNS

    assert seen == [VOICE_DESIGNS["cool_street_deadpan"]]
    health = client.get("/v1/health").json()
    assert "cyberpunk_cool" not in health["voices"]
    assert "voice_aliases" not in health
    assert health["default_voice"] in health["voices"]


def test_speech_rejects_an_explicitly_empty_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    app = locate_fastapi_app()
    patch_generation(monkeypatch, app, lambda *_a, **_k: b"RIFFfakeWAVEfmt ")

    response = TestClient(app).post("/v1/audio/speech", json={"input": "hello", "voice": "", "response_format": "wav"})

    assert response.status_code == 400


def test_speech_rejects_an_explicit_null_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    app = locate_fastapi_app()
    patch_generation(monkeypatch, app, lambda *_a, **_k: b"RIFFfakeWAVEfmt ")

    response = TestClient(app).post("/v1/audio/speech", json={"input": "hello", "voice": None, "response_format": "wav"})

    assert response.status_code == 400
