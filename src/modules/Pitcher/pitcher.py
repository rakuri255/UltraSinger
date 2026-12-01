"""Pitcher module"""
import numpy as np

from scipy.io import wavfile

from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted
from modules.Pitcher.pitched_data import PitchedData

_swift_f0_detector = None

# Realistic range for a sung fundamental frequency: C2 (65.4 Hz) to C6 (1046.5 Hz).
# SwiftF0 itself reports pitches up to ~2093 Hz, but above C6 these are almost always
# harmonics locked on during distorted, screamed or breathy parts (and UltraStar's own
# microphone pitch detection does not go that high either).
VOCAL_FMIN = 65.0
VOCAL_FMAX = 1050.0

def _get_detector():
    """Lazy initialize SwiftF0 detector"""
    global _swift_f0_detector
    if _swift_f0_detector is None:
        from swift_f0 import SwiftF0
        # Initialize for general music/speech (wide frequency range) fmin=46.875, fmax=2093.75
        # For speech only: fmin=65, fmax=400
        _swift_f0_detector = SwiftF0(fmin=46.875, fmax=2093.75, confidence_threshold=0.9)
    return _swift_f0_detector


def get_pitch_with_file(
    filename: str,
    pitcher_name: str = "swiftf0",
    device: str = "cpu",
    **kwargs
) -> PitchedData:
    """Pitch detection using selected Strategy (SwiftF0, CREPE, or RMVPE)."""
    from modules.Pitcher.Extractors import PitcherFactory

    strategy = (pitcher_name or "swiftf0").lower()
    pitcher = PitcherFactory.get_pitcher(strategy, **kwargs)
    return pitcher.extract_pitch(filename, device=device)


def get_pitch_with_swift_f0(
    audio: np.ndarray, sample_rate: int
) -> PitchedData:
    """Pitch detection using SwiftF0

    SwiftF0 processes audio at 16kHz with 256-sample hop size internally.
    Returns frames at approximately 62.5 ms intervals.
    """
    detector = _get_detector()

    # Detect pitch
    result = detector.detect_from_array(audio, sample_rate)

    # Convert to PitchedData format
    times = [float(t) for t in result.timestamps]
    frequencies = [float(f) for f in result.pitch_hz]
    # Frames outside the vocal range are not trustworthy -> confidence 0
    confidence = [
        float(c) if VOCAL_FMIN <= f <= VOCAL_FMAX else 0.0
        for f, c in zip(frequencies, result.confidence)
    ]

    return PitchedData(times, frequencies, confidence)


def get_pitched_data_with_high_confidence(
    pitched_data: PitchedData, threshold=0.4
) -> PitchedData:
    """Get frequency with high confidence"""
    new_pitched_data = PitchedData([], [], [])
    for i, conf in enumerate(pitched_data.confidence):
        if conf > threshold:
            new_pitched_data.times.append(pitched_data.times[i])
            new_pitched_data.frequencies.append(pitched_data.frequencies[i])
            new_pitched_data.confidence.append(pitched_data.confidence[i])

    return new_pitched_data


class Pitcher:
    """Docstring"""
