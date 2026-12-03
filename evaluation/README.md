# UltraSinger evaluation

This tool exists to measure the accuracy of UltraSinger.

It takes a directory of known-good UltraStar format files, runs them through UltraSinger, and compares the output to the
original files.

The idea is, that as you make changes to UltraSinger, you can run this tool to see how the changes affect the accuracy
of UltraSinger. The tool will reuse any cached files from previous runs, as long as the configuration used to generate the cache is the same.

## Measurements taken

### Pitch

#### Base measurements

| measurement                          | description                                                                                                                       |
|--------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------|
| input_match_ratio                    | ratio of how many of the pitch datapoints in the **input** can be found as an exact match in the _output_                         |
| output_match_ratio                   | ratio of how many of the pitch datapoints in the _output_ can be found as an exact match in the **input**                         |
| no_pitch_where_should_be_pitch_ratio | ratio of how many of the datapoints in the **input** have a pitch, where the corresponding datapoint in the _output_ has no pitch |
| pitch_where_should_be_no_pitch_ratio | ratio of how many of the datapoints in the _output_ have a pitch, where the corresponding datapoint in the **input** has no pitch |

#### Measurements after transposing the output

For these measurements the output is transposed by up to 12 half-steps, and the octave is being ignored when comparing
to the input. Whichever half-step value scores highest is used. This accounts for octave mismatches and wrongly
transposed inputs

| measurement                                        | description                                                                                                                        |
|----------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------|
| best_input_pitch_shift_match_ratio                 | same as input_match_ratio but after transposing the _output_ to achieve the highest possible input_match_ratio                     |
| matching_input_best_output_pitch_shift_match_ratio | the corresponding output_match_ratio when transposing the same amount of half-steps as used for best_input_pitch_shift_match_ratio |
| best_output_pitch_shift_match_ratio                | same as output_match_ratio but after transposing the _output_ to achieve the highest possible output_match_ratio                   |
| matching_output_best_input_pitch_shift_match_ratio | the corresponding input_match_ratio when transposing the same amount of half-steps as used for best_output_pitch_shift_match_ratio |



## Which script should I run?

- `UltraSingerEvaluation.py` **runs the actual evaluation**. It processes each reference song and compares the generated pitches with the pitches in the supplied UltraStar file. Run this first.
- `UltraSingerMetaEvaluation.py` **summarizes previous evaluation runs**. It reads their `run.json` files from `evaluation/output`; it does not process songs or create a new run. Run it after at least one successful evaluation. It prints statistics for each run, but does not calculate a direct run-to-run difference.

## Running the evaluation

You need the project environment and FFmpeg set up as described in the root README. Copy `evaluation/input/config/example.local.py` to `evaluation/input/config/local.py` and customize the settings if needed.

By default, songs are read from `evaluation/input/songs`. To use another location, set `settings.test_songs_input_folder` in `local.py` to the **parent folder** containing your song folders, for example:

```python
settings.test_songs_input_folder = r"D:\UltraStar\SongsForEvaluation"
```

Each song must be in its own subfolder and include its UltraStar `.txt` file and the audio file referenced by that file:

```text
D:\UltraStar\SongsForEvaluation\
  Song A\
    song.txt
    audio.mp3
  Song B\
    song.txt
    audio.mp3
```

From the repository root, start the actual evaluation:

```powershell
.\.venv\Scripts\python.exe src\UltraSingerEvaluation.py
```

The first run can take a while. It writes generated song files and a `run.json` to a timestamped folder under `evaluation/output`. Processing cache is stored in each input song folder and reused on later runs.

After at least one successful run, summarize the saved results:

```powershell
.\.venv\Scripts\python.exe src\UltraSingerMetaEvaluation.py
```

The evaluator measures pitch accuracy. With the current `main` behavior, UltraStar `.txt` inputs are re-pitched from their existing lyrics and timing; this does not evaluate automatic transcription accuracy.

## Directory structure

```
evaluation
├───input
│   ├───config # programmatic configuration of UltraSingerEvaluation
│   │   │   example.local.py # example configuration file, copy this and name it local.py
│   │   │   local.py # your configuration file, UltraSingerEvaluation will look for this file
│   │   │
│   └───songs # this is the directory that contains the known-good songs to run through UltraSinger and then compare against
│       ├───Jonathan Coulton - A Talk with George
│       │   │   audio.mp3
│       │   │   background.jpg
│       │   │   cover.jpg
│       │   │   license.txt
│       │   │   song.txt # known good input UltraStar txt file. UltraSingerEvaluation compares this to the output of UltraSinger
│       │   │
│       │   └───cache # this cache will be reused for subsequent evaluation runs
│       │       │   swiftf0_True.json # the cached file's name contains the configuration used to generate it
│       │       │   Jonathan Coulton - A Talk with George.wav
│       │       │   Jonathan Coulton - A Talk with George_denoised.wav
│       │       │   Jonathan Coulton - A Talk with George_mono.wav
│       │       │   Jonathan Coulton - A Talk with George_mute.wav
│       │       │   whisper_large-v2_cuda_None_None_16_None_en.json # the cached file's name contains the configuration used to generate it
│       │       │
│       │       └───separated
│       │           └───htdemucs
│       │               └───audio
│       │                       no_vocals.wav
│       │                       vocals.wav
│       │
│       ├───...
│       │   │   ...
│       │
│       └───Many - Songs
│           │   ...
│
└───output
    └───2024-07-27_16-58-27
        │   run.json
        │
        └───songs
            ├───Jonathan Coulton - A Talk with George
            │       Jonathan Coulton - A Talk with George.txt # UltraStar txt file generated by UltraSinger
            │
            ├───...
            │       ....txt # UltraStar txt file generated by UltraSinger
            │
            └───Many - Songs
                    Many - Songs.txt # UltraStar txt file generated by UltraSinger
```

## TODO

- automate comparison in [UltraSingerMetaEvaluation.py](..%2Fsrc%2FUltraSingerMetaEvaluation.py) instead of just printing each run's measurements
- currently only pitch accuracy is being measured, text accuracy should be measured as well
- the cached file's configuration is part of their filename, this will quickly become unmanageable, a better way to store this information should be found
- the tool could verify that there are no changes according to git and store the latest commit hash for a test run ([TestRun.py](..%2Fsrc%2Fmodules%2FEvaluation%2FTestRun.py))