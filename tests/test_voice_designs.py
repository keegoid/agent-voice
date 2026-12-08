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
