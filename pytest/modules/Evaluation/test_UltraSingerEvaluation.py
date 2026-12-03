from types import SimpleNamespace

import UltraSingerEvaluation


def test_find_ultrastar_song_accepts_audio_tag(tmp_path, monkeypatch):
    song_path = tmp_path / "song.txt"
    song_path.write_text("", encoding="utf-8")
    parsed_song = SimpleNamespace(mp3="", audio="song.ogg")
    monkeypatch.setattr(
        UltraSingerEvaluation.ultrastar_parser,
        "parse",
        lambda _: parsed_song,
    )

    assert UltraSingerEvaluation.find_ultrastar_song(str(tmp_path)) == (
        str(song_path),
        parsed_song,
    )
