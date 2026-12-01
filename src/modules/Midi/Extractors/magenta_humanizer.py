"""Deterministic timing variation for MIDI segments."""
import random
from modules.console_colors import (
    ULTRASINGER_HEAD,
    blue_highlighted,
    green_highlighted,
)
from modules.Midi.MidiSegment import MidiSegment


def apply_magenta_humanize(
    midi_segments: list[MidiSegment],
    audio_duration: float = None,
    seed: int = 42,
) -> list[MidiSegment]:
    """Apply deterministic, small timing variations to extracted MIDI segments.

    Pitch and word metadata are preserved; segments remain ordered, non-overlapping,
    and bounded by the optional audio duration.

    Args:
        midi_segments: List of MidiSegment objects to humanize.
        audio_duration: Optional audio duration in seconds.
        seed: Random seed for repeatable timing variation.

    Returns:
        List of humanized MidiSegment objects.
    """
    if not midi_segments:
        return []

    print(
        f"{ULTRASINGER_HEAD} Applying {blue_highlighted('MIDI timing variation')}"
    )

    rng = random.Random(seed)
    humanized = []
    min_duration = 0.045  # Semi-Markov physiological duration floor

    duration_limit = max(0.0, float(audio_duration)) if audio_duration is not None else None
    for seg in midi_segments:
        phase_jitter = rng.uniform(-0.008, 0.010)

        new_start = max(0.0, seg.start + phase_jitter)
        new_end = max(new_start + min_duration, seg.end + rng.uniform(-0.005, 0.008))
        if humanized:
            new_start = max(new_start, humanized[-1].end)
        if duration_limit is not None:
            if new_start >= duration_limit:
                break
            new_end = min(new_end, duration_limit)
        if new_end <= new_start:
            continue

        seg_copy = MidiSegment(
            start=round(new_start, 3),
            end=round(new_end, 3),
            note=seg.note,
            word=seg.word,
            is_word_end=seg.is_word_end,
            is_line_end=seg.is_line_end,
            is_freestyle=seg.is_freestyle,
        )
        if seg_copy.end <= seg_copy.start:
            continue
        if hasattr(seg, "player_id"):
            seg_copy.player_id = seg.player_id
        humanized.append(seg_copy)

    print(
        f"{ULTRASINGER_HEAD} {green_highlighted('Adjusted timing')} for "
        f"{len(humanized)} notes with deterministic micro-variation."
    )
    return humanized
