"""Tests for ultrastar_txt_converter.py"""

import tempfile
import unittest
from unittest.mock import patch

from modules.ProcessData import MediaInfo
from modules.Ultrastar.converter.ultrastar_txt_converter import (
    create_ultrastar_txt_from_automation,
    extract_year,
)
from modules.Ultrastar.ultrastar_txt import FormatVersion


class TestUltrastarTxtConverter(unittest.TestCase):

    def test_extract_year(self):
        years = {extract_year("2023-12-31"), extract_year("2023-12-31 23:59:59"), extract_year("2023/12/31"),
                 extract_year("2023\\12\\31"), extract_year("2023.12.31"), extract_year("2023 12 31"),
                 extract_year("12-31-2023"), extract_year("12/31/2023"), extract_year("12\\31\\2023"),
                 extract_year("12.31.2023"), extract_year("12 31 2023"), extract_year("12-2023"),
                 extract_year("12/2023"), extract_year("2023")}

        for year in years:
            self.assertEqual(year, "2023")

    @patch("modules.Ultrastar.converter.ultrastar_txt_converter.create_ultrastar_txt")
    def test_missing_companion_audio_is_not_written_to_txt(self, create_txt):
        media_info = MediaInfo(title="Title", artist="Artist", bpm=120, audio_extension="mp3")

        with tempfile.TemporaryDirectory() as output_folder:
            create_ultrastar_txt_from_automation(
                "song",
                output_folder,
                [],
                media_info,
                FormatVersion.V1_1_0,
                False,
                "test",
            )

        ultrastar_txt = create_txt.call_args.args[2]
        self.assertIsNone(ultrastar_txt.vocals)
        self.assertIsNone(ultrastar_txt.instrumental)

    @patch("modules.Ultrastar.converter.ultrastar_txt_converter.create_ultrastar_txt")
    def test_legacy_karaoke_txt_is_not_created_without_karaoke_audio(self, create_txt):
        media_info = MediaInfo(title="Title", artist="Artist", bpm=120, audio_extension="mp3")

        with tempfile.TemporaryDirectory() as output_folder:
            create_ultrastar_txt_from_automation(
                "song",
                output_folder,
                [],
                media_info,
                FormatVersion.V1_0_0,
                True,
                "test",
            )

        create_txt.assert_called_once()
