import threading
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from agent_voice import server

URL = "/v1/audio/turns"
PCM = {"Content-Type": "audio/pcm"}


def test_turn_is_memory_only_and_uses_mlx_worker(monkeypatch):
    client = TestClient(server.app)
    worker = server._on_mlx_thread(threading.get_ident)

    def generate(samples, *, language):
        assert threading.get_ident() == worker
        assert language == "en"
        assert samples.dtype == np.float32
        np.testing.assert_array_equal(samples, [-1, 0, 0.5])
        return SimpleNamespace(text="  Hello. ")

    monkeypatch.setattr(server, "get_stt_model", lambda: SimpleNamespace(generate=generate))
    monkeypatch.setattr(server.tempfile, "NamedTemporaryFile", lambda **kw: pytest.fail("disk upload"))
    response = client.post(URL, content=b"\x00\x80\x00\x00\x00\x40", headers=PCM)
    assert response.json() == {"text": "Hello."}


def test_health_and_invalid_turns_do_not_load_models(monkeypatch):
    monkeypatch.setattr(server, "get_stt_model", lambda: pytest.fail("loaded Whisper"))
    monkeypatch.setattr(server, "get_tts_model", lambda: pytest.fail("loaded TTS"))
    monkeypatch.setattr(server, "MAX_STT_UPLOAD_BYTES", 4)
    client = TestClient(server.app)
    assert client.get("/v1/health").json()["stt_turn_format"] == "pcm_s16le_16000_mono"
    assert client.post(URL, content=b"ab").status_code == 415
    for data in (b"", b"x"):
        assert client.post(URL, content=data, headers=PCM).status_code == 400
    assert client.post(URL, content=b"abcdef", headers=PCM).status_code == 413


def test_turn_error_excludes_audio_and_exception_details(monkeypatch):
    def unavailable():
        raise RuntimeError("private detail")

    monkeypatch.setattr(server, "get_stt_model", unavailable)
    response = TestClient(server.app).post(URL, content=b"ab", headers=PCM)
    assert response.status_code == 500
    assert "private detail" not in response.text
