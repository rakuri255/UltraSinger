"""BS-Roformer Vocal Separation Strategy using audio-separator."""
import gc
import hashlib
import os
import shutil

import numpy as np
import soundfile as sf

from modules.console_colors import (
    ULTRASINGER_HEAD,
    blue_highlighted,
    red_highlighted,
)
from modules.Audio.Separators.base_separator import BaseVocalSeparator


class BSRoformerSeparator(BaseVocalSeparator):
    """Concrete separator using BS-Roformer (State-Of-The-Art vocal isolation)."""

    DEFAULT_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    MEL_BAND_MODEL = "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt"
    KIM_VOCAL_2_MODEL = "Kim_Vocal_2.onnx"

    MODEL_ALIASES = {
        "bs_roformer": DEFAULT_MODEL,
        "bs-roformer": DEFAULT_MODEL,
        "roformer": DEFAULT_MODEL,
        "mel_band": MEL_BAND_MODEL,
        "mel_band_roformer": MEL_BAND_MODEL,
        "mel-band-roformer": MEL_BAND_MODEL,
        "mel-band": MEL_BAND_MODEL,
        "melband": MEL_BAND_MODEL,
        "kim": KIM_VOCAL_2_MODEL,
        "kim_vocal": KIM_VOCAL_2_MODEL,
        "kim_vocal_2": KIM_VOCAL_2_MODEL,
        "kim-vocal": KIM_VOCAL_2_MODEL,
    }

    def separate(
        self,
        input_audio_path: str,
        cache_dir: str,
        device: str = "cpu",
        model_name: str = None,
        skip_cache: bool = False,
    ) -> tuple[str, str]:
        model_key = (model_name or "").lower().strip()
        model = self.MODEL_ALIASES.get(model_key, model_name or self.DEFAULT_MODEL)
        print(
            f"{ULTRASINGER_HEAD} Separating vocals with SOTA {blue_highlighted('BS-Roformer / Mel-Band')} "
            f"(model: {blue_highlighted(model)}, worker: {red_highlighted(device)})"
        )

        try:
            from audio_separator.separator import Separator
        except ImportError as exc:
            raise ImportError(
                "The 'audio-separator' package is required for BS-Roformer separation. "
                "Install it using: pip install 'audio-separator[gpu]'"
            ) from exc

        song_stem = os.path.splitext(os.path.basename(input_audio_path))[0]
        model_key = hashlib.sha256(model.encode("utf-8")).hexdigest()[:12]
        out_dir = os.path.join(cache_dir, "separated", "bs_roformer", model_key, song_stem)
        os.makedirs(out_dir, exist_ok=True)

        std_vocals = os.path.join(out_dir, "vocals.wav")
        std_instrumental = os.path.join(out_dir, "no_vocals.wav")

        # Reuse existing separation if already cached
        if (
            not skip_cache
            and os.path.isfile(std_vocals)
            and os.path.isfile(std_instrumental)
        ):
            return std_vocals, std_instrumental

        import logging
        model_dir = os.path.expanduser("~/.cache/audio-separator-models")
        os.makedirs(model_dir, exist_ok=True)

        separator = Separator(
            output_dir=out_dir,
            output_format="WAV",
            model_file_dir=model_dir,
            log_level=logging.WARNING,
        )
        if device == "cpu":
            separator.torch_device = "cpu"

        separator.load_model(model)
        output_files = separator.separate(input_audio_path)

        # Identify vocals vs instrumental from generated filenames
        v_path = None
        instrumental_paths = []
        for f in output_files:
            full_path = os.path.join(out_dir, os.path.basename(f))
            fname_lower = os.path.basename(f).lower()
            if "vocal" in fname_lower and "instrumental" not in fname_lower and "no_vocal" not in fname_lower:
                v_path = full_path
            else:
                instrumental_paths.append(full_path)

        if v_path and os.path.isfile(v_path):
            if v_path != std_vocals:
                shutil.copy2(v_path, std_vocals)
        instrumental_paths = [path for path in instrumental_paths if os.path.isfile(path)]
        if len(instrumental_paths) == 1:
            if instrumental_paths[0] != std_instrumental:
                shutil.copy2(instrumental_paths[0], std_instrumental)
        elif instrumental_paths:
            stems = []
            sample_rate = None
            channels = 1
            frame_count = 0
            for path in instrumental_paths:
                stem_audio, stem_rate = sf.read(path, dtype="float32", always_2d=True)
                if sample_rate is None:
                    sample_rate = stem_rate
                elif stem_rate != sample_rate:
                    raise ValueError("Separator returned stems with different sample rates.")
                channels = max(channels, stem_audio.shape[1])
                frame_count = max(frame_count, len(stem_audio))
                stems.append(stem_audio)

            instrumental = np.zeros((frame_count, channels), dtype=np.float32)
            for stem_audio in stems:
                if stem_audio.shape[1] == 1 and channels > 1:
                    stem_audio = np.repeat(stem_audio, channels, axis=1)
                elif stem_audio.shape[1] != channels:
                    raise ValueError("Separator returned stems with incompatible channel counts.")
                instrumental[:len(stem_audio)] += stem_audio
            peak = float(np.max(np.abs(instrumental))) if instrumental.size else 0.0
            if peak > 1.0:
                instrumental /= peak
            sf.write(std_instrumental, instrumental, sample_rate, subtype="PCM_16")

        # Free VRAM immediately after separation
        del separator
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        return std_vocals, std_instrumental
