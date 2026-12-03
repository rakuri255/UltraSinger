# programmatically customize settings for evaluation runs

from Settings import Settings


def init_settings() -> Settings:
    settings = Settings()
    settings.language = "en"
    # Optional: set this to a parent folder containing one subfolder per song.
    # None uses evaluation/input/songs.
    settings.test_songs_input_folder = None
    # settings.test_songs_input_folder = r"D:\UltraStar\SongsForEvaluation"
    settings.create_midi = False
    settings.create_plot = False
    settings.calculate_score = True
    settings.create_karaoke = False
    settings.keep_cache = True
    settings.ignore_audio = True
    # settings.whisper_batch_size = 12
    # settings.whisper_compute_type = "int8"
    # settings.test_songs_input_folder = "C:/Users/Benedikt/git/songs/Creative Commons"
    # settings.skip_cache_vocal_separation = True
    # settings.skip_cache_denoise_vocal_audio = True
    # settings.skip_cache_transcription = True
    # settings.skip_cache_pitch_detection = True


    return settings


user_settings = init_settings()
