from __future__ import annotations

from agent_voice.voices import VOICE_DESIGNS


def test_chesapeake_designs_lock_adult_gender_and_lower_register() -> None:
    assert VOICE_DESIGNS["chesapeake_balanced"] == (
        "A warm adult male British baritone, friendly and steady, not too formal, "
        "like someone "
        "who's right there with you. Clear, reassuring, but never stiff."
    )
    assert VOICE_DESIGNS["chesapeake_balanced_female"] == (
        "A warm adult female British contralto, friendly and steady, not too formal, "
        "like someone "
        "who's right there with you. Clear, reassuring, but never stiff."
        " Maintain one consistent speaker identity for the entire output: same timbre, "
        "pitch center, age, accent, microphone distance, and vocal texture from "
        "sentence to sentence. Emotional swings should change only cadence, pause "
        "length, intensity, and emphasis. Do not morph into a different voice, "
        "character, register, accent, or age between sentences."
    )


def test_retired_voice_names_resolve_to_public_voices() -> None:
    from agent_voice.voices import RETIRED_VOICE_ALIASES, resolve_voice

    assert len(VOICE_DESIGNS) == 4
    assert RETIRED_VOICE_ALIASES
    for retired, replacement in RETIRED_VOICE_ALIASES.items():
        assert retired not in VOICE_DESIGNS
        assert replacement in VOICE_DESIGNS
        assert resolve_voice(retired) == replacement
    assert resolve_voice("fig_warm_deadpan") == "fig_warm_deadpan"
    assert resolve_voice("not_a_voice") == "not_a_voice"


def test_server_default_voice_comes_from_env_then_state_file(tmp_path, monkeypatch) -> None:
    from agent_voice import server

    monkeypatch.setenv("AGENT_VOICE_HOME", str(tmp_path))
    monkeypatch.delenv("AGENT_VOICE_DEFAULT_VOICE", raising=False)
    monkeypatch.delenv("AGENT_VOICE_NOTIFY_DEFAULT_VOICE", raising=False)
    assert server._default_voice() == "chesapeake_balanced"

    (tmp_path / "default-voice").write_text("fig_warm_deadpan\n", encoding="utf-8")
    assert server._default_voice() == "fig_warm_deadpan"
    assert server._notify_default_voice() == "fig_warm_deadpan"

    (tmp_path / "default-voice").write_text("cyberpunk_cool\n", encoding="utf-8")
    assert server._default_voice() == "cool_street_deadpan"

    monkeypatch.setenv("AGENT_VOICE_DEFAULT_VOICE", "chesapeake_balanced_female")
    assert server._default_voice() == "chesapeake_balanced_female"

    monkeypatch.setenv("AGENT_VOICE_DEFAULT_VOICE", "not_a_voice")
    assert server._default_voice() == "chesapeake_balanced"
