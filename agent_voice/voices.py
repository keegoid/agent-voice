"""Public voice-design presets."""

from __future__ import annotations

_CONSISTENT_SPEAKER = (
    " Maintain one consistent speaker identity for the entire output: same timbre, "
    "pitch center, age, accent, microphone distance, and vocal texture from "
    "sentence to sentence. Emotional swings should change only cadence, pause "
    "length, intensity, and emphasis. Do not morph into a different voice, "
    "character, register, accent, or age between sentences."
)

_CHESAPEAKE_BALANCED = (
    "A warm adult male British baritone, friendly and steady, not too formal, "
    "like someone "
    "who's right there with you. Clear, reassuring, but never stiff."
)

_CHESAPEAKE_BALANCED_FEMALE = (
    "A warm adult female British contralto, friendly and steady, not too formal, "
    "like someone "
    "who's right there with you. Clear, reassuring, but never stiff."
    + _CONSISTENT_SPEAKER
)

_COOL_STREET_DEADPAN = (
    "A young woman voice actor with a mid-range tone and dry deadpan confidence. "
    "Street-smart, neon-lit back-alley cool under pressure. "
    "Not bubbly and no high-pitched or fast-paced genki."
    + _CONSISTENT_SPEAKER
)

_FIG_WARM_DEADPAN = (
    "A young woman voice actor with a mid-range tone and dry deadpan confidence. "
    "Street-smart, neon-lit back-alley cool under pressure. Not bubbly and no "
    "high-pitched or fast-paced genki. A touch warmer and more human, with a "
    "faint dry half-smile under the words."
    + _CONSISTENT_SPEAKER
)

VOICE_DESIGNS: dict[str, str] = {
    "chesapeake_balanced": _CHESAPEAKE_BALANCED,
    "chesapeake_balanced_female": _CHESAPEAKE_BALANCED_FEMALE,
    "cool_street_deadpan": _COOL_STREET_DEADPAN,
    "fig_warm_deadpan": _FIG_WARM_DEADPAN,
}

# Presets retired on 2026-12-08 (the public catalog is the four voices above).
# A stored config that still names one gets the nearest public voice instead of
# an error; these names are accepted but never listed as voices.
RETIRED_VOICE_ALIASES: dict[str, str] = {
    "anime_genki": "chesapeake_balanced_female",
    "anime_villain": "chesapeake_balanced_female",
    "anime_sultry": "chesapeake_balanced_female",
    "anime_energetic": "chesapeake_balanced_female",
    "anime_whisper": "chesapeake_balanced_female",
    "peng_mythic": "chesapeake_balanced_female",
    "warm_wisdom": "chesapeake_balanced_female",
    "sultry_commanding": "chesapeake_balanced_female",
    "cool_figment_rain": "cool_street_deadpan",
    "cyberpunk_cool": "cool_street_deadpan",
    "questline_deadpan": "cool_street_deadpan",
    "cyberpunk_cool_male": "chesapeake_balanced",
    "male_boardroom_baritone": "chesapeake_balanced",
    "male_market_floor_tenor": "chesapeake_balanced",
    "male_editorial_bass": "chesapeake_balanced",
    "male_mission_control_commander": "chesapeake_balanced",
}


def resolve_voice(name: str) -> str:
    """Map a retired preset name to its public replacement; other names pass through."""
    return RETIRED_VOICE_ALIASES.get(name, name)
