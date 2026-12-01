from unittest.mock import patch

from modules.ProcessData import ProcessData
from modules.plot import create_plots


@patch("modules.plot.plot")
@patch("modules.plot.__plot_spectrogram")
def test_create_plots_without_separation_skips_vocals_spectrogram(
    mock_spectrogram, mock_plot, tmp_path
):
    process_data = ProcessData()
    process_data.process_data_paths.processing_audio_path = "processing.wav"

    create_plots(process_data, str(tmp_path))

    mock_spectrogram.assert_called_once_with("processing.wav", str(tmp_path), "processing audio")
    mock_plot.assert_called_once_with(None, str(tmp_path), [])
