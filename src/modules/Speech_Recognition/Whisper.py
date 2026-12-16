"""Whisper Speech Recognition Module"""
import os
import inspect
import textwrap

# Set environment variable to handle cuDNN loading issues
# CUDA_MODULE_LOADING=LAZY allows PyTorch to continue even if some cuDNN modules are not found
#os.environ['CUDA_MODULE_LOADING'] = 'LAZY'

import numpy as np
import torch

# Fix for PyTorch 2.6+ compatibility with omegaconf and old models
# MUST be done before importing whisperx or any other modules that use torch.load
# Monkey-patch torch.load to use weights_only=False for compatibility with older models
# This is necessary because PyTorch 2.6+ changed the default to weights_only=True
# but WhisperX/Pyannote models were saved with pickle and require weights_only=False
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    # Force weights_only=False regardless of what was passed
    kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

import whisperx
from whisperx.audio import SAMPLE_RATE, N_SAMPLES, log_mel_spectrogram
from enum import Enum
from torch.cuda import OutOfMemoryError

from modules.Speech_Recognition.TranscriptionResult import TranscriptionResult
from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, red_highlighted
from modules.Speech_Recognition.TranscribedData import TranscribedData, from_whisper

#Addition for numbers to words
import re
import ast
from num2words import num2words

#Addition for numbers to words
re_split_preserve_space = re.compile(r'(\d+|\W+|\w+)')


MEMORY_ERROR_MESSAGE = f"{ULTRASINGER_HEAD} {blue_highlighted('whisper')} ran out of GPU memory; reduce --whisper_batch_size or force usage of cpu with --force_cpu"

class WhisperModel(Enum):
    """Whisper model"""
    TINY = "tiny"
    BASE = "base"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE_V1 = "large-v1"
    LARGE_V2 = "large-v2"
    LARGE_V3 = "large-v3"


# Voice activity detection (VAD): WhisperX only transcribes the parts of the audio its VAD finds speech in.
# Its VAD models are trained on speech, so held notes, melismas and vocalizations ("oh oh") can be skipped,
# and those parts get no lyrics and no notes. These options let users try another VAD or lower its thresholds.
VAD_METHODS = ("pyannote", "silero")
DEFAULT_VAD_METHOD = "pyannote"
DEFAULT_VAD_ONSET = 0.5  # WhisperX's default: speech starts when its probability goes above this
DEFAULT_VAD_OFFSET = 0.363  # WhisperX's default: speech ends when its probability goes below this


def parse_vad_method(value: str) -> str:
    """A VAD method name for WhisperX, or ValueError."""
    method = value.strip().lower()
    if method not in VAD_METHODS:
        raise ValueError(f"'{value}' is not a valid VAD method. Use one of: {', '.join(VAD_METHODS)}")
    return method


def parse_vad_threshold(value: str) -> float:
    """A VAD threshold, a probability between 0 and 1 (exclusive), or ValueError."""
    try:
        threshold = float(value)
    except ValueError:
        raise ValueError(f"'{value}' is not a number between 0 and 1")
    if not 0 < threshold < 1:
        raise ValueError(f"{value} is not between 0 and 1")
    return threshold


def vad_load_options(method: str, onset: float, offset: float) -> dict:
    """The VAD arguments for whisperx.load_model."""
    return {"vad_method": method, "vad_options": {"vad_onset": onset, "vad_offset": offset}}


def vad_cache_suffix(method: str, onset: float, offset: float) -> str:
    """Part of the transcription cache name: empty with the default VAD, so existing caches stay valid."""
    if (method, onset, offset) == (DEFAULT_VAD_METHOD, DEFAULT_VAD_ONSET, DEFAULT_VAD_OFFSET):
        return ""
    return f"_vad-{method}-{onset}-{offset}"

#Addition for numbers to words (Using previous code from louispan in PR#135)
def number_to_words(line,language='en'):
    # https://github.com/m-bain/whisperX
    # Transcript words which do not contain characters in the alignment models dictionary e.g. "2014." or "£13.60" cannot be aligned and therefore are not given a timing.
    # Therefore, convert numbers to words
    out_tokens = []
    in_tokens = re_split_preserve_space.findall(line)
    for token in in_tokens:
        try:
            num = ast.literal_eval(token)
            try:
                out_tokens.append(num2words(num, lang=language))
            except NotImplementedError:
                print(
                    f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} Unknown language for number transcription. Keeping number as numeric characters for line: {line}, token: {token}"
                )
        except Exception:
            out_tokens.append(token)
    return ''.join(out_tokens) 

def replace_code_lines(source, start_token, end_token,
                       replacement, escape_tokens=True):
    """Replace the source code between `start_token` and `end_token`
    in `source` with `replacement`. The `start_token` portion is included
    in the replaced code. If `escape_tokens` is True (default),
    escape the tokens to avoid them being treated as a regular expression."""

    if escape_tokens:
        start_token = re.escape(start_token)
        end_token = re.escape(end_token)

    def replace_with_indent(match):
        indent = match.group(1)
        return textwrap.indent(replacement, indent)

    return re.sub(r"^(\s+)({}[\s\S]+?)(?=^\1{})".format(start_token, end_token),
                  replace_with_indent, source, flags=re.MULTILINE)

def transcribe_with_whisper(
    audio_path: str,
    model: WhisperModel,
    device="cpu",
    alignment_model: str = None,
    batch_size: int = 16,
    compute_type: str = None,
    language: str = None,
    keep_numbers: bool = False,
    vad_method: str = DEFAULT_VAD_METHOD,
    vad_onset: float = DEFAULT_VAD_ONSET,
    vad_offset: float = DEFAULT_VAD_OFFSET,
) -> TranscriptionResult:
    """Transcribe with whisper"""
    # Info: Regardless of the audio sampling rate used in the original audio file, whisper resample the audio signal to 16kHz (via ffmpeg). So the standard input from (44.1 or 48 kHz) should work.
    print(
        f"{ULTRASINGER_HEAD} Loading {blue_highlighted('whisper')} with model {blue_highlighted(model.value)} and {red_highlighted(device)} as worker"
    )
    if alignment_model is not None:
        print(f"{ULTRASINGER_HEAD} using alignment model {blue_highlighted(alignment_model)}")
    if vad_cache_suffix(vad_method, vad_onset, vad_offset):
        print(f"{ULTRASINGER_HEAD} using {blue_highlighted(vad_method)} VAD with onset {blue_highlighted(str(vad_onset))} and offset {blue_highlighted(str(vad_offset))}")

    # Fixme: Why it is not none for cpu?
    #compute_type = "int8"
    if compute_type is None:
        compute_type = "float16" if device == "cuda" else "int8"

    try:
        torch.cuda.empty_cache()
        loaded_whisper_model = whisperx.load_model(
            model.value, language=language, device=device, compute_type=compute_type,
            **vad_load_options(vad_method, vad_onset, vad_offset),
        )

        audio = whisperx.load_audio(audio_path)

        if language is None:
            language = detect_language_on_vocals(loaded_whisper_model, audio)

        print(f"{ULTRASINGER_HEAD} Transcribing {audio_path}")

        result = loaded_whisper_model.transcribe(
            audio, batch_size=batch_size, language=language
        )

        detected_language = result["language"]
        if language is None:
            language = detected_language

        # load alignment model and metadata
        try:
            model_a, metadata = whisperx.load_align_model(
                language_code=language, device=device, model_name=alignment_model
            )
        except ValueError as ve:
            print(
                f"{red_highlighted(f'{ve}')}"
                f"\n"
                f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} Unknown language. "
                f"Try add it with --align_model [huggingface]."
            )
            raise ve

        #Addition for numbers to words (Using previous code from louispan in PR#135)
        if keep_numbers == False: 
            for obj in result["segments"]:
                obj["text"] = number_to_words(obj["text"],language)

        # align whisper output
        result_aligned = whisperx.align(
            result["segments"],
            model_a,
            metadata,
            audio,
            device,
            return_char_alignments=False,
        )

        transcribed_data = convert_to_transcribed_data(result_aligned)

        return TranscriptionResult(transcribed_data, detected_language)
    except ValueError as value_error:
        # Restore original torch.load in case of error
        torch.load = _original_torch_load

        if (
            "Requested float16 compute type, but the target device or backend do not support efficient float16 computation."
            in str(value_error.args[0])
        ):
            print(value_error)
            print(
                f"{ULTRASINGER_HEAD} Your GPU does not support efficient float16 computation; run UltraSinger with '--whisper_compute_type int8'"
            )

        raise value_error
    except OutOfMemoryError as oom_exception:
        # Restore original torch.load in case of error
        torch.load = _original_torch_load

        print(oom_exception)
        print(MEMORY_ERROR_MESSAGE)
        raise oom_exception
    except Exception as exception:
        # Restore original torch.load in case of error
        torch.load = _original_torch_load

        if "CUDA failed with error out of memory" in str(exception.args[0]):
            print(exception)
            print(MEMORY_ERROR_MESSAGE)
        raise exception
    finally:
        # Restore original torch.load after models are loaded
        # This ensures other modules (like pitch detection) are not affected by the monkey-patch
        torch.load = _original_torch_load


def detect_language_on_vocals(loaded_whisper_model, audio, max_windows: int = 3):
    """Detect the language only on parts of the audio that contain singing.

    whisperx detects the language on the first 30 seconds of the audio. For songs this is
    often an instrumental intro (muted before transcription), which makes the detection
    close to random. Instead, silent frames are dropped and the language probabilities of
    up to `max_windows` 30 second windows of singing are summed up.
    Returns None if detection fails, so whisperx falls back to its own detection.
    """
    try:
        sample_rate = SAMPLE_RATE
        window_samples = N_SAMPLES  # 30 seconds
        frame = sample_rate // 10  # 100 ms

        usable = len(audio) - len(audio) % frame
        if usable == 0:
            return None
        frames = audio[:usable].reshape(-1, frame)
        rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1))
        voiced = frames[rms > 1e-3].reshape(-1)
        if voiced.shape[0] < sample_rate * 5:
            # Not enough singing to do better than whisperx itself
            return None

        model_n_mels = loaded_whisper_model.model.feat_kwargs.get("feature_size") or 80
        language_scores = {}
        window_count = min(max_windows, max(1, voiced.shape[0] // window_samples))
        for i in range(window_count):
            window = voiced[i * window_samples:(i + 1) * window_samples]
            padding = max(0, window_samples - window.shape[0])
            segment = log_mel_spectrogram(window, n_mels=model_n_mels, padding=padding)
            encoder_output = loaded_whisper_model.model.encode(segment)
            results = loaded_whisper_model.model.model.detect_language(encoder_output)
            for language_token, probability in results[0]:
                language_code = language_token[2:-2]
                language_scores[language_code] = language_scores.get(language_code, 0.0) + probability

        language = max(language_scores, key=language_scores.get)
        probability = language_scores[language] / window_count
        print(
            f"{ULTRASINGER_HEAD} Detected language {blue_highlighted(language)} "
            f"({probability:.2f}) on {window_count} vocal window(s)"
        )
        return language
    except Exception as exception:
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Language detection on vocals failed:')} {exception}")
        return None


def convert_to_transcribed_data(result_aligned):
    transcribed_data = []
    for segment in result_aligned["segments"]:
        for obj in segment["words"]:
            vtd = from_whisper(obj)  # create custom Word object
            vtd.word = vtd.word + " "  # add space to end of word
            if len(obj) < 4:
                #Addition for numbers to words (Using previous code from louispan in PR#135)
                if len(transcribed_data) == 0: # if the first word doesn't have any timing data
                    vtd.start = 0.0
                    vtd.end = 0.1
                    msg = f'Error: There is no timestamp for word: "{obj["word"]}". ' \
                        f'Fixing it by placing it at beginning. At start: {vtd.start} end: {vtd.end}. Fix it manually!'
                else:
                    previous = transcribed_data[-1] if len(transcribed_data) != 0 else TranscribedData()
                    vtd.start = previous.end + 0.1
                    vtd.end = previous.end + 0.2
                    msg = f'Error: There is no timestamp for word: "{obj["word"]}". ' \
                          f'Fixing it by placing it after the previous word: "{previous.word}". At start: {vtd.start} end: {vtd.end}. Fix it manually!'
                print(f"{red_highlighted(msg)}")
            transcribed_data.append(vtd)  # and add it to list
    return transcribed_data
