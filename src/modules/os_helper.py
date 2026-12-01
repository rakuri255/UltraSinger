"""OS helper functions."""

import hashlib
import os
import shutil

from modules.console_colors import ULTRASINGER_HEAD, red_highlighted


def create_folder(folder_name: str) -> None:
    """Creates a folder if it doesn't exist."""
    print(f"{ULTRASINGER_HEAD} Creating output folder. -> {folder_name}")
    is_exist = os.path.exists(folder_name)
    if not is_exist:
        os.makedirs(folder_name)


def move(original: str, target: str) -> None:
    """Moves a file from one location to another."""
    shutil.move(original, target)


def copy(original: str, target: str) -> None:
    """Copies a file from one location to another."""
    shutil.copy(original, target)


def rename(original: str, target: str) -> None:
    """Renames a file."""
    os.rename(original, target)


def current_executor_path() -> str:
    """Current executor path"""
    return os.getcwd()


def path_join(path1: str, path2: str) -> str:
    """Joins two paths together"""
    return os.path.join(path1, path2)


def get_cache_folder_path(
    cache_override_path: str | None,
    output_folder_path: str,
    input_file_path: str,
    audio_file_path: str,
) -> str:
    """Get an input-specific cache folder, fingerprinting the source audio."""
    if cache_override_path is None:
        return os.path.join(output_folder_path, "cache")

    cache_identity = input_file_path
    if not input_file_path.lower().startswith(("http://", "https://")):
        cache_identity = os.path.normcase(os.path.abspath(input_file_path))
    cache_digest = hashlib.sha256(cache_identity.encode("utf-8"))
    cache_digest.update(b"\0")
    with open(audio_file_path, "rb") as audio_file:
        for chunk in iter(lambda: audio_file.read(1024 * 1024), b""):
            cache_digest.update(chunk)
    cache_key = cache_digest.hexdigest()
    return os.path.join(cache_override_path, cache_key)


def check_file_exists(file_path: str) -> bool:
    """Checks if a file exists."""
    return os.path.isfile(file_path)


def check_if_folder_exists(song_output: str) -> bool:
    """Checks if a folder exists."""
    return os.path.isdir(song_output)


def remove_folder(cache_path):
    """Removes a folder."""
    shutil.rmtree(cache_path)


FILENAME_REPLACEMENTS = (('?:"', ""), ("<", "("), (">", ")"), ("/\\|*", "-"))


def sanitize_filename(fname: str) -> str:
    """Sanitize filename"""
    for old, new in FILENAME_REPLACEMENTS:
        for char in old:
            fname = fname.replace(char, new)
    if fname.endswith("."):
        fname = fname.rstrip(" .")  # Windows does not like trailing periods
    return fname


def get_unused_song_output_dir(path: str) -> str:
    """Get an unused song output dir"""
    # check if dir exists and add (i) if it does
    i = 1
    if check_if_folder_exists(path):
        path = f"{path} ({i})"
    else:
        return path

    while check_if_folder_exists(path):
        path = path.replace(f"({i - 1})", f"({i})")
        i += 1
        if i > 999:
            print(
                f"{ULTRASINGER_HEAD} {red_highlighted('Error: Could not create output folder! (999) is the maximum number of tries.')}"
            )
            raise ValueError("Could not create output folder! (999) is the maximum number of tries.")
    return path
