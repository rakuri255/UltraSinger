# Version: 0.0.14.dev1
Date: 2026.12.03
- Changes:
  - Add an evaluation workflow for comparing generated pitches with existing UltraStar songs
  - Add options for Whisper's voice activity detection (`--whisper_vad_method`, `--whisper_vad_onset`, `--whisper_vad_offset`), so sung parts it skips can get lyrics and notes
  - Fix reading UltraStar files in re-pitch mode that are not UTF-8 (CP1252, CP1250) or start with a byte order mark


# Version: 0.0.13
Date: 2026.12.02
- Changes:
  - Fix the Whisper model selection
  - Improve Whisper language detection with confidence scores and by checking sung sections instead of only the first 30 seconds
  - Improve command-line arguments so boolean options do not require explicit `true` or `false` values
  - Add interactive mode
  - Add a Google Colab notebook
  - Allow users to specify a custom FFmpeg path
  - Show the GPU name and VRAM
  - Improve MusicBrainz search and download cover images and their URLs
  - Fix the MusicBrainz client and retry requests after network failures
  - Use embedded file tags (such as ID3) for song metadata
  - Avoid treating audio files with embedded cover art as videos
  - Fix TXT input handling
  - Prevent line breaks before the final 'E' marker in UltraStar TXT files
  - Download YouTube audio or video only once
  - Support video files as input
  - Handle YouTube JavaScript challenges with Deno
  - Improve scale detection and make musical key detection more stable
  - Add quantization by key and reduce impossible pitch outliers in generated notes
  - Add an option to bypass vocal separation, with a safety check
  - Support shared, input-specific caches and invalidate them when the source audio changes
  - Use SwiftF0 instead of CREPE for pitch detection
  - Fix shifted pitches in re-pitch mode
  - Fix BPM detection and force Whisper to use the CPU when required
  - Fix crashes when score calculation is disabled
  - Handle zero- or negative-length MIDI segments without aborting
  - Fix timing drift in the UltraStar writer
  - Prevent silence splitting from breaking words apart
  - Add Docker container image publishing and fix the publishing workflow
  - Add support for running on macOS and fix building there
  - Fix installer compatibility with uv and SwiftF0, including installation paths containing spaces and macOS Python version checks
  - Fix installation issues caused by WhisperX
  - Update the uv lockfile and fix pyproject.toml syntax and implicit dependency mismatches
  - Upgrade librosa and switch from pyhyphen-reloaded to pyhyphen
  - Upgrade to Python 3.12


# Version: 0.0.12
Date: 2024.12.19
- Changes:
  - Reduce Memory usage by clearing cache in whisper
  - Add lyrics to midi file
  - Split word by note changes
  - Upgrade UltraStar Format to Version 1.2.0 (Use of VIDEOURL)
  - Use yt with cookies
  - Some docker container improvements
  - Fix keep-cache option
  - Fix numbers in lyrics and transcribtion
  - Fix model path option
  - Fix error in PDF sheet generation
  - Fix hypen language download
  - Fix install scripts
  - Some bug fixes and improved error handling and logs

# Version: 0.0.11
Date: 2024.07.06
- Changes:
  - Better linebreak calculation
  - Remove cache folder when finished
  - Remove audio from yt video
  - Added install and start scripts
  - Added Docker support
  - Added sheet music generation

# Version: 0.0.10
Date: 2024.05.01
- Fix:
  - remove whitespace from the beginning and end of title and artist
  - image conversion to jpeg for transparent or RGBA
  - index out of range error in when list is empty from musicbrainz

# Version: 0.0.9
Date: 2024.02.06
- Fix:
  - Re-Pitch mode now re-pitch the audio again
  - Re-Pitch mode now show the text and lines in plot

# Version: 0.0.8
Date: 2024.01.03
- Changes:
  - Plot words
- Fix:
  - Missing word lines in plot

# Version: 0.0.7
Date: 2023.12.29
- Changes:
  - Added format version support for 0.3.0, 1.0.0 and 1.1.0

# Version: 0.0.6
Date: 2023.12.28
- Changes:
  - Optimized the removing of silence in transcription data
  - Mute the processing audio in parts where no singing is detected
  - Plot muted audio

# Version: 0.0.5
Date: 2023.12.23
- Changes:
  - Format GENRE string
  - Extract year from date

# Version: 0.0.4
Date: 2023.12.16
- Changes:
  - Optimized the conversion to Mono
  - Removed limitation to mp3 and wav audio formats
  - Added option float32 to demucs