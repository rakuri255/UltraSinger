"""Tests for ultrastar_parser.py"""

import codecs
import tempfile
import unittest
import os
from unittest.mock import patch, MagicMock
from modules.Ultrastar.ultrastar_parser import parse, parse_ultrastar_txt


class TestUltraStarParser(unittest.TestCase):
    @patch("modules.Ultrastar.ultrastar_parser.parse")
    @patch("modules.Ultrastar.ultrastar_parser.os.path.dirname")
    @patch("modules.os_helper.create_folder")
    def test_parse_ultrastar_txt(self, mock_create_folder, mock_dirname, mock_parse):
        # Arrange
        mock_parse.return_value = MagicMock(mp3="test.mp3",
                                            artist="  Test Artist  ",
                                            # Also test leading and trailing whitespaces
                                            title="  Test Title  ")  # Also test leading and trailing whitespaces

        mock_dirname.return_value = os.path.join("path", "to", "input")
        output_file_path = os.path.join("path", "to", "output")

        mock_create_folder.return_value = None

        # Act
        result = parse_ultrastar_txt(mock_dirname.return_value, output_file_path)

        # Assert
        self.assertEqual(result, ("Test Artist - Test Title",
                                  os.path.join("path", "to", "output", "Test Artist - Test Title"),
                                  os.path.join("path", "to", "input", "test.mp3"),
                                  mock_parse.return_value,
                                  "mp3"))
        #
        mock_parse.assert_called_once()
        mock_dirname.assert_called_once()
        mock_create_folder.assert_called_once()

    def parse_bytes(self, content: bytes):
        with tempfile.TemporaryDirectory() as folder:
            input_file = os.path.join(folder, "song.txt")
            with open(input_file, "wb") as file:
                file.write(content)
            return parse(input_file)

    def test_parse_encodings(self):
        header = "#TITLE:{title}\r\n#ARTIST:Test Artist\r\n#MP3:test.mp3\r\n#BPM:300\r\n#GAP:0\r\n"
        notes = ": 0 4 0 {word}\r\nE\r\n"
        cases = [
            ("utf-8", b"", "", "Für dich…", "schön"),
            ("utf-8", codecs.BOM_UTF8, "", "Für dich…", "schön"),
            ("cp1252", b"", "", "Für dich…", "schön"),
            ("cp1252", b"", "#ENCODING:CP1252\r\n", "Für dich…", "schön"),
            ("cp1250", b"", "#ENCODING:CP1250\r\n", "Příliš žluťoučký", "kůň"),
            # A valid UTF-8 file stays UTF-8, even if the tag was not updated
            ("utf-8", b"", "#ENCODING:CP1250\r\n", "Příliš žluťoučký", "kůň"),
        ]

        for encoding, bom, tag, title, word in cases:
            with self.subTest(encoding=encoding, bom=bom, tag=tag):
                text = header.format(title=title) + tag + notes.format(word=word)

                result = self.parse_bytes(bom + text.encode(encoding))

                self.assertEqual(result.title, title)
                self.assertEqual(result.artist, "Test Artist")
                self.assertEqual(result.mp3, "test.mp3")
                self.assertEqual([note.word for note in result.UltrastarNoteLines], [word])
