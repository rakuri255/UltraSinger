import unittest

from UltraSinger import merge_syllable_segments
from modules.Midi.MidiSegment import MidiSegment
from modules.Midi.midi_creator import (
    apply_extracted_midi_notes,
    create_midi_instrument,
    create_midi_note_from_pitched_data,
    create_midi_notes_from_pitched_data,
    get_most_confident_note,
)
from modules.Pitcher.pitched_data import PitchedData
from modules.Speech_Recognition.TranscribedData import TranscribedData

A4 = 440.0
E4 = 329.63


class TestCreateMidiInstrument(unittest.TestCase):
    def test_keeps_valid_segments(self):
        segments = [
            MidiSegment(note="C4", start=1.0, end=2.0, word="a"),
            MidiSegment(note="D4", start=2.5, end=4.0, word="b"),
        ]

        instrument = create_midi_instrument(segments)

        self.assertEqual(2, len(instrument.notes))
        self.assertEqual([1.0, 2.5], [note.start for note in instrument.notes])

    def test_skips_degenerate_segments(self):
        segments = [
            MidiSegment(note="C4", start=1.0, end=2.0, word="a"),
            MidiSegment(note="C4", start=3.0, end=3.0, word="b"),
            MidiSegment(note="E4", start=5.0, end=4.0, word="c"),
        ]

        instrument = create_midi_instrument(segments)

        self.assertEqual(1, len(instrument.notes))
        self.assertEqual(1.0, instrument.notes[0].start)


class GetMostConfidentNoteTest(unittest.TestCase):
    def test_prefers_frames_above_threshold(self):
        # Many weak A4 frames, few confident E4 frames -> E4
        freqs = [A4] * 6 + [E4] * 2
        confs = [0.3] * 6 + [0.9] * 2
        self.assertEqual("E4", get_most_confident_note(freqs, confs))

    def test_weighted_vote_when_no_frame_above_threshold(self):
        # Fewer frames but higher confidence wins the weighted vote
        freqs = [A4] * 3 + [E4] * 2
        confs = [0.05] * 3 + [0.35] * 2
        self.assertEqual("E4", get_most_confident_note(freqs, confs))

    def test_returns_none_without_usable_frames(self):
        self.assertIsNone(get_most_confident_note([1900.0, 1950.0], [0.0, 0.0]))


class CreateMidiNotesTest(unittest.TestCase):
    def test_extracted_notes_are_mapped_to_transcript_segments(self):
        transcript_segments = [
            MidiSegment("C4", 1.0, 1.5, "la "),
            MidiSegment("D4", 1.5, 2.0, "la "),
        ]
        extracted_segments = [
            MidiSegment("E4", 1.1, 1.45, ""),
            MidiSegment("F4", 1.5, 1.9, ""),
        ]

        result = apply_extracted_midi_notes(transcript_segments, extracted_segments)

        self.assertEqual(["E4", "F4"], [segment.note for segment in result])
        self.assertEqual(["la ", "la "], [segment.word for segment in result])

    def test_segment_without_usable_frames_keeps_previous_note(self):
        times = [i * 0.1 for i in range(20)]
        # first segment: confident E4, second segment: only zero confidence harmonics
        frequencies = [E4] * 10 + [1950.0] * 10
        confidence = [0.9] * 10 + [0.0] * 10
        pitched_data = PitchedData(times, frequencies, confidence)

        segments = create_midi_notes_from_pitched_data(
            [0.0, 1.0], [0.9, 1.9], ["word ", "~ "], pitched_data
        )

        self.assertEqual("E4", segments[0].note)
        self.assertEqual("E4", segments[1].note)

    def test_negative_duration_returns_without_pitch_extraction(self):
        pitched_data = PitchedData([0.0, 0.1, 0.2], [440.0, 440.0, 440.0], [1.0, 1.0, 1.0])

        segment = create_midi_note_from_pitched_data(0.2, 0.0, pitched_data, "word")

        self.assertEqual((0.2, 0.0, "word"), (segment.start, segment.end, segment.word))


class MergeSyllableSegmentsTest(unittest.TestCase):
    def test_does_not_merge_to_an_end_before_the_previous_start(self):
        transcribed = [
            TranscribedData(word="word", start=1.0, end=2.0, is_word_end=False),
            TranscribedData(word="~", start=0.5, end=0.75),
        ]
        midi_segments = [
            MidiSegment(note="C4", start=1.0, end=2.0, word="word"),
            MidiSegment(note="C4", start=0.5, end=0.75, word="~"),
        ]

        merged_midi, _ = merge_syllable_segments(midi_segments, transcribed, 120)

        self.assertEqual([(1.0, 2.0), (0.5, 0.75)], [
            (segment.start, segment.end) for segment in merged_midi
        ])


if __name__ == "__main__":
    unittest.main()
