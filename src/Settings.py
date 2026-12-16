from dataclasses import dataclass
from typing import Optional

from dataclasses_json import dataclass_json

from modules.Audio.separation import DemucsModel
from modules.Speech_Recognition.Whisper import WhisperModel, DEFAULT_VAD_METHOD, DEFAULT_VAD_ONSET, DEFAULT_VAD_OFFSET
from modules.Ultrastar.ultrastar_txt import FormatVersion


@dataclass_json
@dataclass
class Settings:
    APP_VERSION: str = "0.0.14.dev1"
    CONFIDENCE_THRESHOLD: float = 0.6
    CONFIDENCE_PROMPT_TIMEOUT: int = 4

    create_midi: bool = True
    create_plot: bool = False
    create_audio_chunks: bool = False
    hyphenation: bool = True
    use_separated_vocal: bool = True
    create_karaoke: bool = True
    ignore_audio: bool = False
    input_file_is_ultrastar_txt: bool = False
    keep_cache: bool = False
    interactive_mode: bool = False
    user_ffmpeg_path: str = ""
    quantize_to_key: bool = True
    metadata_source: str = "auto"

    # Process data paths
    input_file_path: str = ""
    output_folder_path: str = ""
    language: Optional[str] = None
    format_version: FormatVersion = FormatVersion.V1_2_0

    # Demucs
    demucs_model: DemucsModel = DemucsModel.HTDEMUCS

    # Whisper
    transcriber: str = "whisper"
    whisper_model: WhisperModel = WhisperModel.LARGE_V2
    whisper_align_model: Optional[str] = None
    whisper_batch_size: int = 16
    whisper_compute_type: Optional[str] = None
    whisper_vad_method: str = DEFAULT_VAD_METHOD
    whisper_vad_onset: float = DEFAULT_VAD_ONSET
    whisper_vad_offset: float = DEFAULT_VAD_OFFSET
    keep_numbers: bool = False

    # Device
    pytorch_device: str = "cpu"
    force_cpu: bool = False
    force_whisper_cpu: bool = False

    # MuseScore and yt-dlp
    musescore_path: Optional[str] = None
    cookiefile: Optional[str] = None

    # UltraSinger evaluation configuration
    test_songs_input_folder: Optional[str] = None
    cache_override_path: Optional[str] = None
    skip_cache_vocal_separation: bool = False
    skip_cache_denoise_vocal_audio: bool = False
    skip_cache_transcription: bool = False
    skip_cache_pitch_detection: bool = False
    calculate_score: bool = True
