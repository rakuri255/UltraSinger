import os

from modules.os_helper import get_cache_folder_path


def test_cache_override_isolated_by_input(tmp_path):
    cache_root = str(tmp_path / "cache")
    output_folder = str(tmp_path / "output")
    first_input = str(tmp_path / "first.mp3")
    second_input = str(tmp_path / "second.mp3")
    with open(first_input, "wb") as audio_file:
        audio_file.write(b"first song")
    with open(second_input, "wb") as audio_file:
        audio_file.write(b"second song")

    first_cache = get_cache_folder_path(cache_root, output_folder, first_input, first_input)
    second_cache = get_cache_folder_path(cache_root, output_folder, second_input, second_input)

    assert first_cache != second_cache
    assert first_cache == get_cache_folder_path(cache_root, output_folder, first_input, first_input)
    assert os.path.dirname(first_cache) == cache_root


def test_cache_override_invalidates_when_audio_contents_change(tmp_path):
    cache_root = str(tmp_path / "cache")
    input_path = str(tmp_path / "song.mp3")
    audio_path = str(tmp_path / "processed-song.mp3")
    with open(audio_path, "wb") as audio_file:
        audio_file.write(b"original audio")

    original_cache = get_cache_folder_path(cache_root, "", input_path, audio_path)
    assert original_cache == get_cache_folder_path(cache_root, "", input_path, audio_path)

    with open(audio_path, "wb") as audio_file:
        audio_file.write(b"replacement audio")
    replacement_cache = get_cache_folder_path(cache_root, "", input_path, audio_path)

    assert replacement_cache != original_cache


def test_default_cache_folder_remains_in_output_folder(tmp_path):
    output_folder = str(tmp_path / "output")

    assert get_cache_folder_path(None, output_folder, "song.mp3", "song.mp3") == os.path.join(
        output_folder, "cache"
    )
