import pytest

from modules.Evaluation.PitchEvaluation import (
    FREESTYLE,
    NO_PITCH,
    compare_pitches,
    map_to_datapoints,
)
from modules.Ultrastar.ultrastar_txt import (
    UltrastarNoteLine,
    UltrastarTxtNoteTypeTag,
    UltrastarTxtValue,
)


def make_song(
    note_type,
    pitch,
    start_beat=0,
    duration=1,
    gap="0",
    bpm="30",
):
    song = UltrastarTxtValue()
    song.gap = gap
    song.bpm = bpm
    song.UltrastarNoteLines = [
        UltrastarNoteLine(
            startBeat=start_beat,
            startTime=0,
            endTime=0,
            duration=duration,
            pitch=pitch,
            word="test",
            noteType=note_type,
        )
    ]
    return song


def make_song_with_notes(notes):
    song = UltrastarTxtValue()
    song.gap = "0"
    song.bpm = "30"
    song.UltrastarNoteLines = [
        UltrastarNoteLine(
            startBeat=index,
            startTime=0,
            endTime=0,
            duration=1,
            pitch=pitch,
            word=f"note-{index}",
            noteType=note_type,
        )
        for index, (pitch, note_type) in enumerate(notes)
    ]
    return song


def test_map_to_datapoints_keeps_gaps_and_freestyle_notes():
    song = UltrastarTxtValue()
    song.gap = "0"
    song.bpm = "30"
    song.UltrastarNoteLines = [
        UltrastarNoteLine(
            startBeat=0,
            startTime=0,
            endTime=0,
            duration=1,
            pitch=12,
            word="first",
            noteType=UltrastarTxtNoteTypeTag.NORMAL,
        ),
        UltrastarNoteLine(
            startBeat=2,
            startTime=0,
            endTime=0,
            duration=1,
            pitch=0,
            word="second",
            noteType=UltrastarTxtNoteTypeTag.FREESTYLE,
        ),
    ]

    expected = [12] * 50 + [NO_PITCH] * 50 + [FREESTYLE] * 50
    assert map_to_datapoints(song) == expected


def test_compare_pitches_treats_freestyle_reference_as_matching_any_pitch():
    reference = make_song(UltrastarTxtNoteTypeTag.FREESTYLE, pitch=0)
    generated = make_song(UltrastarTxtNoteTypeTag.NORMAL, pitch=12)

    result = compare_pitches(reference, generated)

    assert result[0] == 1.0
    assert result[1] == 1.0
    assert result[4:] == (0.0, 0.0)


def test_map_to_datapoints_applies_gap_only_once():
    gap_based = make_song(
        UltrastarTxtNoteTypeTag.NORMAL,
        pitch=12,
        gap="100",
        bpm="150",
    )
    beat_based = make_song(
        UltrastarTxtNoteTypeTag.NORMAL,
        pitch=12,
        start_beat=1,
        bpm="150",
    )

    assert map_to_datapoints(gap_based) == map_to_datapoints(beat_based)


def test_map_to_datapoints_preserves_adjacent_samples():
    single_note = make_song(
        UltrastarTxtNoteTypeTag.NORMAL,
        pitch=12,
        duration=2,
        bpm="150",
    )
    adjacent_notes = make_song(
        UltrastarTxtNoteTypeTag.NORMAL,
        pitch=12,
        bpm="150",
    )
    adjacent_notes.UltrastarNoteLines.append(
        UltrastarNoteLine(
            startBeat=1,
            startTime=0,
            endTime=0,
            duration=1,
            pitch=12,
            word="adjacent",
            noteType=UltrastarTxtNoteTypeTag.NORMAL,
        )
    )

    assert map_to_datapoints(single_note) == map_to_datapoints(adjacent_notes)
    assert len(map_to_datapoints(single_note)) == 20


def test_compare_pitches_counts_exact_matches_in_zero_shift_ratios():
    song = make_song(UltrastarTxtNoteTypeTag.NORMAL, pitch=12)

    result = compare_pitches(song, song)

    assert result[2][0] == 1.0
    assert result[3][0] == 1.0


def test_compare_pitches_counts_octave_matches_in_zero_shift_ratios():
    reference = make_song(UltrastarTxtNoteTypeTag.NORMAL, pitch=12)
    generated = make_song(UltrastarTxtNoteTypeTag.NORMAL, pitch=24)

    result = compare_pitches(reference, generated)

    assert result[0] == 0.0
    assert result[1] == 0.0
    assert result[2][0] == 1.0
    assert result[3][0] == 1.0


def test_compare_pitches_uses_signed_modulo_for_transposition_buckets():
    reference = make_song_with_notes(
        [
            (0, UltrastarTxtNoteTypeTag.NORMAL),
            (11, UltrastarTxtNoteTypeTag.NORMAL),
        ]
    )
    generated = make_song_with_notes(
        [
            (1, UltrastarTxtNoteTypeTag.NORMAL),
            (12, UltrastarTxtNoteTypeTag.NORMAL),
        ]
    )

    result = compare_pitches(reference, generated)

    assert result[2][11] == 1.0
    assert result[3][11] == 1.0
    assert result[2][1] == 0.0
    assert result[3][1] == 0.0


def test_compare_pitches_includes_freestyle_matches_in_every_shift_bucket():
    reference = make_song_with_notes(
        [
            (0, UltrastarTxtNoteTypeTag.FREESTYLE),
            (12, UltrastarTxtNoteTypeTag.NORMAL),
        ]
    )
    generated = make_song_with_notes(
        [
            (12, UltrastarTxtNoteTypeTag.NORMAL),
            (13, UltrastarTxtNoteTypeTag.NORMAL),
        ]
    )

    result = compare_pitches(reference, generated)

    assert result[2][0] == 0.5
    assert result[3][0] == 0.5
    assert result[2][11] == 1.0
    assert result[3][11] == 1.0


def test_compare_pitches_handles_empty_generated_output():
    reference = make_song(UltrastarTxtNoteTypeTag.NORMAL, pitch=12)
    generated = UltrastarTxtValue()
    generated.gap = "0"
    generated.bpm = "30"

    result = compare_pitches(reference, generated)

    assert result[0] == 0.0
    assert result[1] == 0.0
    assert result[4:] == (0.0, 1.0)


def test_compare_pitches_rejects_reference_without_pitch_datapoints():
    reference = make_song(
        UltrastarTxtNoteTypeTag.NORMAL,
        pitch=12,
        duration=0,
    )
    generated = make_song(UltrastarTxtNoteTypeTag.NORMAL, pitch=12)

    with pytest.raises(ValueError, match="Reference contains no pitch datapoints"):
        compare_pitches(reference, generated)
