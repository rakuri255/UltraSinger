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


def make_song(note_type, pitch):
    song = UltrastarTxtValue()
    song.gap = "0"
    song.bpm = "30"
    song.UltrastarNoteLines = [
        UltrastarNoteLine(
            startBeat=0,
            startTime=0,
            endTime=0,
            duration=1,
            pitch=pitch,
            word="test",
            noteType=note_type,
        )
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

    assert map_to_datapoints(song) == (
        [12] * 50 + [NO_PITCH] * 49 + [FREESTYLE] * 50
    )


def test_compare_pitches_treats_freestyle_reference_as_matching_any_pitch():
    reference = make_song(UltrastarTxtNoteTypeTag.FREESTYLE, pitch=0)
    generated = make_song(UltrastarTxtNoteTypeTag.NORMAL, pitch=12)

    result = compare_pitches(reference, generated)

    assert result[0] == 1.0
    assert result[1] == 1.0
    assert result[4:] == (0.0, 0.0)
