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
