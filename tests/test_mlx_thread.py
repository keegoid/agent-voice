from __future__ import annotations

from typing import Any

import pytest

fastapi_testclient = pytest.importorskip("fastapi.testclient")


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
