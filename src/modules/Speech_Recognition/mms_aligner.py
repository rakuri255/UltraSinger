"""MMS-FA (Meta Multilingual Mobile Speech Forced Aligner) Alignment Module.

Provides robust forced alignment for sustained singing vowels (>3s) using
torchaudio.pipelines.MMS_FA with graceful fallback to standard Wav2Vec2.
"""
import gc
import torch
from modules.console_colors import (
    ULTRASINGER_HEAD,
    blue_highlighted,
    gold_highlighted,
    red_highlighted,
)


def align_segments_with_mms_fa(
    segments: list[dict],
    audio_path: str,
    device: str = "cpu",
) -> list[dict] | None:
    """Align segments using torchaudio MMS_FA forced aligner.

    Args:
        segments: List of Whisper transcription segment dicts.
        audio_path: Path to vocal audio file.
        device: 'cuda' or 'cpu'.

    Returns:
        Aligned segments list with word and char timings, or None if fallback needed.
    """
    print(
        f"{ULTRASINGER_HEAD} Aligning phonemes with SOTA {blue_highlighted('MMS-FA')} "
        f"(Meta Multilingual Forced Aligner, sustained vowel support, worker: {red_highlighted(device)})"
    )

    model = None
    try:
        import torchaudio

        if not hasattr(torchaudio.pipelines, "MMS_FA"):
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('MMS_FA not available in this torchaudio build; falling back to wav2vec2.')}")
            return None

        bundle = torchaudio.pipelines.MMS_FA
        model = bundle.get_model().to(device)
        model.eval()
        tokenizer = bundle.get_tokenizer()
        aligner = bundle.get_aligner()
        token_to_char = {token_id: char for char, token_id in bundle.get_dict().items()}

        waveform, sr = torchaudio.load(audio_path)
        if sr != bundle.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, bundle.sample_rate)
            waveform = resampler(waveform)
            sr = bundle.sample_rate

        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        waveform = waveform.to(device)
        aligned_segments = []
        audio_duration = waveform.size(1) / sr

        for seg in segments:
            seg_copy = dict(seg)
            text = seg.get("text", "").strip()
            if not text:
                aligned_segments.append(seg_copy)
                continue

            words = text.split()
            normalized_words = [
                "".join(char for char in word.lower() if char.isalpha())
                for word in words
            ]
            if any(not word for word in normalized_words):
                return None

            seg_start = max(0.0, float(seg.get("start", 0.0)))
            seg_end = min(audio_duration, float(seg.get("end", seg_start + 1.0)))
            if seg_end <= seg_start:
                return None

            start_sample = int(round(seg_start * sr))
            end_sample = min(waveform.size(1), int(round(seg_end * sr)))
            segment_waveform = waveform[:, start_sample:end_sample]
            if segment_waveform.size(1) == 0:
                return None

            tokens = tokenizer(normalized_words)
            with torch.inference_mode():
                emission, _ = model(segment_waveform)
            word_spans = aligner(emission[0], tokens)
            frame_duration = (seg_end - seg_start) / emission.size(1)

            word_list = []
            char_list = []
            for word, normalized_word, spans in zip(words, normalized_words, word_spans):
                if not spans:
                    return None
                word_start = seg_start + min(span.start for span in spans) * frame_duration
                word_end = seg_start + max(span.end for span in spans) * frame_duration
                word_chars = []
                for char_index, span in enumerate(spans):
                    char = token_to_char.get(span.token)
                    if not char:
                        char = normalized_word[min(char_index, len(normalized_word) - 1)]
                    char_item = {
                        "char": char,
                        "start": round(seg_start + span.start * frame_duration, 3),
                        "end": round(seg_start + span.end * frame_duration, 3),
                        "score": float(span.score),
                    }
                    word_chars.append(char_item)
                    char_list.append(char_item)

                word_list.append({
                    "word": word,
                    "start": round(word_start, 3),
                    "end": round(word_end, 3),
                    "score": sum(item["score"] for item in word_chars) / len(word_chars),
                    "chars": word_chars,
                })

            seg_copy["words"] = word_list
            seg_copy["chars"] = char_list
            aligned_segments.append(seg_copy)

        return aligned_segments
    except Exception as exc:
        print(
            f"{ULTRASINGER_HEAD} {gold_highlighted('MMS-FA aligner notice:')} "
            f"Could not complete MMS alignment ({exc}). Falling back to standard Wav2Vec2."
        )
        return None
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
