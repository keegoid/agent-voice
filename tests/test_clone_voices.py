from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

fastapi_testclient = pytest.importorskip("fastapi.testclient")


@pytest.fixture
def voices_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("AGENT_VOICE_VOICES_DIR", str(tmp_path))
    (tmp_path / "steady.wav").write_bytes(b"RIFF0000WAVE")
    (tmp_path / "steady.txt").write_text("A reference line.\n", encoding="utf-8")
    (tmp_path / "no_text.wav").write_bytes(b"RIFF0000WAVE")
    return tmp_path


def test_clone_voice_needs_both_recording_and_transcript(voices_dir: Path) -> None:
    import agent_voice.server as server

    clone = server.clone_voice("steady")
    assert clone is not None and clone.text == "A reference line." and clone.audio_path == voices_dir / "steady.wav"
    assert server.clone_voice("no_text") is None
    assert server.clone_voice("missing") is None
    assert server.clone_voice_names() == ["steady"]


@pytest.mark.parametrize("name", ["../steady", "steady/../steady", "/etc/passwd", "", ".hidden", "a" * 65])
def test_clone_voice_refuses_names_that_could_leave_the_voices_dir(voices_dir: Path, name: str) -> None:
    import agent_voice.server as server

    assert server.clone_voice(name) is None


def test_speech_routes_a_cloned_voice_to_the_clone_path(voices_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    seen: dict[str, Any] = {}

    def fake_generate(**kwargs: Any) -> bytes:
        seen.update(kwargs)
        return b"RIFF-fake"

    monkeypatch.setattr(server, "generate_audio", fake_generate)
    monkeypatch.setattr(server.mute_state, "is_muted", lambda: False)
    client = fastapi_testclient.TestClient(server.app)
    r = client.post("/v1/audio/speech", json={"model": "qwen3-tts", "input": "Hello there.", "voice": "steady", "response_format": "wav"})
    assert r.status_code == 200, r.text
    assert seen["clone"].name == "steady" and seen["instruct"] == ""

    seen.clear()
    r = client.post("/v1/audio/speech", json={"model": "qwen3-tts", "input": "Hello.", "voice": "cool_street_deadpan", "response_format": "wav"})
    assert r.status_code == 200 and "clone" not in seen and seen["instruct"]

    r = client.post("/v1/audio/speech", json={"model": "qwen3-tts", "input": "Hello.", "voice": "nobody", "response_format": "wav"})
    assert r.status_code == 400 and "steady" in r.json()["detail"]["voices"]


def test_health_lists_cloned_voices_without_loading_models(voices_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    monkeypatch.setattr(server, "get_clone_model", lambda: pytest.fail("health must not load the clone model"))
    body = fastapi_testclient.TestClient(server.app).get("/v1/health").json()
    assert body["cloned_voices"] == ["steady"] and body["clone_model_id"] == server.CLONE_MODEL_ID


def test_mlx_thread_runs_jobs_on_one_thread_reentrantly_and_returns_errors() -> None:
    import threading

    import agent_voice.server as server

    seen: list[int] = []

    def inner() -> int:
        seen.append(threading.get_ident())
        return 7

    def outer() -> int:
        seen.append(threading.get_ident())
        return server._on_mlx_thread(inner) + 1  # re-entrant: must not deadlock

    results = [server._on_mlx_thread(outer) for _ in range(3)]
    worker_results: list[int] = []
    t = threading.Thread(target=lambda: worker_results.append(server._on_mlx_thread(outer)))
    t.start()
    t.join(10)
    assert results == [8, 8, 8] and worker_results == [8]
    assert len(set(seen)) == 1 and seen[0] != threading.get_ident()

    def boom() -> None:
        raise ValueError("bad job")

    with pytest.raises(ValueError, match="bad job"):
        server._on_mlx_thread(boom)
    assert server._on_mlx_thread(inner) == 7  # the worker survives a failed job


def test_clone_segment_passes_reference_and_transcript_to_base_model(voices_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    import agent_voice.server as server

    monkeypatch.setattr(server, "_clone_reference_audio", lambda model, clone: "REF-AUDIO")
    calls: dict[str, Any] = {}

    class Result:
        audio = np.zeros(2400, dtype=np.float32)
        sample_rate = 24000
        token_count = 1

    class FakeBase:
        sample_rate = 24000

        def generate(self, **kwargs: Any) -> Any:
            calls.update(kwargs)
            return iter([Result()])

        def generate_voice_design(self, **kwargs: Any) -> Any:
            pytest.fail("a cloned voice must not use VoiceDesign")

    clone = server.clone_voice("steady")
    server._on_mlx_thread(
        server._generate_audio_segment, model=FakeBase(), text="Hello there.", instruct="", language="English",
        max_tokens=64, seed=1, clone=clone,
    )
    assert calls["ref_audio"] == "REF-AUDIO" and calls["ref_text"] == "A reference line."
    assert calls["lang_code"] == "english" and calls["split_pattern"] == "" and calls["temperature"] == server.CLONE_TEMPERATURE


def test_voices_dir_expands_tilde_in_agent_voice_home(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent_voice.server as server

    monkeypatch.delenv("AGENT_VOICE_VOICES_DIR", raising=False)
    monkeypatch.setenv("AGENT_VOICE_HOME", "~/av-home")
    assert server._voices_dir() == Path("~/av-home").expanduser() / "voices"


def test_a_non_utf8_transcript_skips_that_voice_without_breaking_health(voices_dir: Path) -> None:
    import agent_voice.server as server

    (voices_dir / "garbled.wav").write_bytes(b"RIFF0000WAVE")
    (voices_dir / "garbled.txt").write_bytes(b"\xff\xfe\xfa not utf-8")
    assert server.clone_voice("garbled") is None
    body = fastapi_testclient.TestClient(server.app).get("/v1/health")
    assert body.status_code == 200 and body.json()["cloned_voices"] == ["steady"]


def test_transcription_waits_for_mlx_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    import agent_voice.server as server

    on_loop: list[str] = []

    def running_loop(where: str) -> None:
        try:
            asyncio.get_running_loop()
            on_loop.append(where)
        except RuntimeError:
            pass

    def fake_get_stt_model() -> object:
        running_loop("model load")
        return object()

    def fake_lines(model: object, path: str, kwargs: dict[str, Any]) -> list[str]:
        return ["hello"]

    real_on_mlx = server._on_mlx_thread

    def watched_on_mlx(fn: Any, *args: Any, **kwargs: Any) -> Any:
        running_loop(getattr(fn, "__name__", "job"))
        return real_on_mlx(fn, *args, **kwargs)

    monkeypatch.setattr(server, "get_stt_model", fake_get_stt_model)
    monkeypatch.setattr(server, "_generate_transcription_lines", fake_lines)
    monkeypatch.setattr(server, "_filter_generation_kwargs", lambda model, kwargs: kwargs)
    monkeypatch.setattr(server, "_on_mlx_thread", watched_on_mlx)
    r = fastapi_testclient.TestClient(server.app).post(
        "/v1/audio/transcriptions",
        data={"model": server.STT_MODEL_ID},
        files={"file": ("sample.wav", b"RIFFfakeWAVEfmt ", "audio/wav")},
    )
    assert r.status_code == 200, r.text
    assert on_loop == []
