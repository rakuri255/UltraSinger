"""Character-level fuzzy matching and ad-lib rejection for UltraSinger.

Inspired by SOTA architectures such as lyric-align to prevent timing drift caused by
humming, ad-libs ("Ahhh", "Mmmm"), and non-lyrical vocalizations at the start of a song.
"""

import math
import re
import unicodedata
import difflib
from collections import Counter
from typing import List, Dict, Any, Tuple, Optional, Union

try:
    from modules.Speech_Recognition.TranscribedData import TranscribedData
except Exception:
    class TranscribedData:
        pass


def normalize_text_for_phonetic_matching(text: str) -> str:
    """Normalize text by removing punctuation, diacritics, and extra whitespace.

    Example: '¡Canté!' -> 'cante', '¿Qué?' -> 'que'
    """
    if not text:
        return ""
    # Decompose Unicode characters and remove diacritics.
    nfkd = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(c for c in nfkd if not unicodedata.combining(c))
    # Keep only alphanumeric characters.
    return re.sub(r"[^\w]", "", without_accents)


def character_level_similarity(word_a: str, word_b: str) -> float:
    """Calculate character-level fuzzy similarity between two words in the range [0.0, 1.0].

    Uses the normalized character-sequence matching ratio.
    """
    clean_a = normalize_text_for_phonetic_matching(word_a)
    clean_b = normalize_text_for_phonetic_matching(word_b)

    if not clean_a and not clean_b:
        return 1.0
    if not clean_a or not clean_b:
        return 0.0
    if clean_a == clean_b:
        return 1.0

    return difflib.SequenceMatcher(None, clean_a, clean_b).ratio()


def compute_phonotactic_entropy_and_reduplication(word: str) -> Tuple[float, float]:
    """Calculate Shannon phonotactic entropy H_char(w), in bits, and the bigram
    reduplication index R_redup(w) in [0.0, 1.0].

    Mathematical formulas:
      H_char(w) = - sum_{c in Sigma_w} p(c) * log2(p(c))
      R_redup(w) = 1.0 - (|Unique_Bigrams(w)| / max(1, L - 1))
    """
    clean = normalize_text_for_phonetic_matching(word)
    length = len(clean)
    if length == 0:
        return 0.0, 1.0
    if length == 1:
        return 0.0, 0.0

    counts = Counter(clean)
    entropy = 0.0
    for cnt in counts.values():
        p = cnt / length
        entropy -= p * math.log2(p)

    bigrams = [clean[i : i + 2] for i in range(length - 1)]
    unique_bigrams = len(set(bigrams))
    redup_index = 1.0 - (unique_bigrams / max(1, len(bigrams)))
    return float(entropy), float(redup_index)


# Common grammatical and lexical words that must NEVER be classified as onomatopoeia/scat.
VALID_LEXICAL_WORDS = {
    # Single-vowel words/syllables are lexical ('a', 'e', 'o', 'u', 'y'), and initial
    # syllables like 'E-lla', 'u-na', 'e-se' must never be treated as scat/freestyle.
    "e", "o", "u", "i", "y",
    "la", "a", "de", "el", "un", "una", "en", "te", "me", "se", "le", "lo", "los", "las",
    "ya", "no", "si", "tu", "su", "mi", "va", "da", "ha", "he", "que", "por", "con",
    "sol", "sal", "mar", "luz", "paz", "ser", "ver", "hoy", "soy", "voy", "rey", "ley", "dios",
    "mama", "papa", "bebe", "nene", "nena", "cama", "casa", "nada", "todo", "vida",
    "como", "para", "pero", "mas", "sin", "son", "tan", "van", "dan", "pan", "ese", "esa",
    "eso", "aca", "alla", "asi", "ojo", "oro", "ala", "ola", "oso", "ama", "amo",
    "amor", "corazon", "tiempo", "mundo", "noche", "dia", "agua", "fuego", "cielo",
    "banana", "manana", "semana", "ventana", "campana", "palabra", "camino",
}

# Genuine lexical morphological suffixes and prefixes (Spanish and English) indicating a semantic root.
LEXICAL_MORPH_AFFIXES = (
    "cion", "sion", "miento", "mente", "idad", "anza", "encia", "ando", "iendo",
    "ador", "edora", "ista", "ismo", "able", "ible", "oso", "osa", "ero", "era",
    "tion", "ment", "ness", "ling", "ight", "ough", "ould", "ther", "atio",
)

# Musical taxonomy of non-lexical vocables (a comprehensive list grouped by acoustic-musical function).
VOCABLE_CATEGORY_PATTERNS: Dict[str, re.Pattern] = {
    # 1. Drum/snare/guitar/scratch imitation (fully percussive/unvoiced -> freestyle 'F').
    "instrument_percussion_scratch": re.compile(
        r"^((rat+a*tat+)|(ts+)+(ts+)*|(pa+ta+ta+)|(chika+)+|(wah+)+|dze+n+|"
        r"shh+|psst+|tictac+|plop+|pow+|bang+|boom+|pum+)$",
        re.IGNORECASE,
    ),
    # 2. Hip-hop/reggaeton/trap urban ad-libs (percussive or exclamatory -> freestyle 'F').
    "urban_adlib": re.compile(
        r"^(skrr+t*|brr+a*|prr+a*|wuh+|yah+|yeh+|yeah+|uepa+|wepa+|epa+|mambo+|"
        r"aj+a+|hey+|ey+|huy+|uf+|uff+|bah+|meh+)$",
        re.IGNORECASE,
    ),
    # 3. Scat and jazz (syncopated vocal improvisation).
    "scat_jazz": re.compile(
        r"^((sho+be+do+)|(bop+ba+do+wop+)|(skid+ly(bop)?(do+)?)|(dwe+b(da)?(bop)?)|"
        r"(sco+by(do+by)*(do+)*)|(zap+(zaba+)?(do+)*)|(do+wah+(did+y)*)|(sho+wop+)+|"
        r"skid+ly|dwe+b|sco+by|do+by|zabado+|sho+be+|bop+|wop+|do+wop+)$",
        re.IGNORECASE,
    ),
    # 4. Folk & Celta (Lilting / Puirt à beul)
    "folk_lilting": re.compile(
        r"^((did+le)+(dum+)*|(to+ra+)+(lo+ra+)*|(did+ly(idle)*(um+)*)|"
        r"did+le|did+ly|to+ra+|lo+ra+)$",
        re.IGNORECASE,
    ),
    # 5. Bass/kick/brass/trumpet imitation (with a tonal fundamental).
    "instrument_bass_brass": re.compile(
        r"^((bum+){2,}|(dom+){2,}|ba+dum+|dum+di+dum+|pa+ra+pa+pam+|"
        r"ta+ra+ra+|ta+da+ra+ra+|tu+tu+ru+|bum+|dom+)$",
        re.IGNORECASE,
    ),
    # 6. Pop and rock (choruses and refrains).
    "pop_rock_chorus": re.compile(
        r"^((sha+(la+)+)|(who+a+(oh+)*)|(ye+a*h*){2,}|(na+){2,}|(la+){2,}|(da+){2,}|"
        r"(ta+|da+|ra+|na+|ba+|pa+|la+|za+|sha+){2,})$",
        re.IGNORECASE,
    ),
    # 7. Pure melismatic vowels (requires a repeated vowel or explicit 'h': 'aah', 'oh', 'ooh';
    #    a single 'a'/'e'/'o'/'u' is lexical, not scat).
    "pure_melismatic": re.compile(
        r"^((eh+){2,}|uh+huh+|(ay+){2,}|(o+e+y+)+|uhm+|um+|a{2,}h*|ah+|o{2,}h*|oh+|u{2,}h*|uh+|e{2,}h*|eh+|ay+|"
        r"m{2,}|u{2,}h*m*|uh+m*|w+o+a*h*|w+o+w*|u+o+h+)$",
        re.IGNORECASE,
    ),
}


def compute_markov_cv_periodicity_and_morphology(word: str) -> Tuple[float, bool]:
    """Calculate the Consonant-Vowel Markov-chain transition probability P_CV(w)
    and check whether the word lacks lexical morphological roots or affixes.

    Two-state Markov-chain formula {C, V}:
      P_CV(w) = (N(C -> V) + N(V -> C)) / max(1, L - 1)
    Iterative vocables (e.g. 'l-a-l-a-l-a', 'b-a-d-u-m', 't-a-r-a-r-a') maximize
    periodic C <-> V alternation or use reduced syllable templates without lexical morphemes.
    """
    clean = normalize_text_for_phonetic_matching(word)
    length = len(clean)
    if length <= 1:
        return 0.0, False

    vowels = set("aeiouy")
    states = ["V" if ch in vowels else "C" for ch in clean]
    alternations = sum(1 for i in range(length - 1) if states[i] != states[i + 1])
    p_cv = alternations / max(1, length - 1)

    has_lexical_morphology = (
        clean in VALID_LEXICAL_WORDS
        or any(clean.endswith(aff) or clean.startswith(aff) for aff in LEXICAL_MORPH_AFFIXES)
    )
    return float(p_cv), bool(has_lexical_morphology)


def compute_levenshtein_oov_distance(
    word: str, reference_vocab: Optional[set] = None
) -> Tuple[float, bool]:
    """Calculate the normalized minimum Levenshtein distance d_Lev(w, V) in [0.0, 1.0]
    from the reference lexical vocabulary and determine whether the word is an OOV vocable.

    Formula:
      d_Lev(w, V) = min_{v in V} (1.0 - Sim_char(w, v))
      An OOV vocable satisfies d_Lev(w, V) > 0.45 and lacks standard lexical morphology.
    """
    clean = normalize_text_for_phonetic_matching(word)
    if not clean:
        return 1.0, True

    vocab = reference_vocab if reference_vocab is not None else VALID_LEXICAL_WORDS
    if clean in vocab:
        return 0.0, False

    _, has_morph = compute_markov_cv_periodicity_and_morphology(clean)
    if not vocab:
        return 1.0, not has_morph

    min_dist = min(1.0 - character_level_similarity(clean, v) for v in vocab)
    is_jitanjafora_oov = (min_dist > 0.45) and (not has_morph)
    return float(min_dist), bool(is_jitanjafora_oov)


def detect_closed_mouth_humming_acoustics(
    spectral_centroid_mean: float,
    f0_conf_mean: float,
    rms_cv: float = 0.25,
) -> bool:
    """Formula 2 (language-independent): Detect humming ('Mmmm') using spectral centroid C
    and energy stability.

    When humming with the mouth closed, the lips and cheeks act as a natural low-pass filter:
      C = (sum f(n) * x(n)) / (sum x(n)) < 1000 Hz
      Conf_F0 >= 0.50  y  CV_RMS = sigma_RMS / (mu_RMS + eps) <= 0.55
    """
    return (
        0.0 < spectral_centroid_mean < 1000.0
        and f0_conf_mean >= 0.50
        and rms_cv <= 0.55
    )


def detect_rhythmic_transient_envelope(
    rms_crest_factor: float,
    sustained_duty_cycle: float = 0.35,
) -> bool:
    """Formula 3 (language-independent): Detect rhythmic onomatopoeia and nonsense vocables
    ('Ta-ra-rá', 'Dum-dum') using amplitude-envelope transients.

      T_crest = max(RMS) / (mean(RMS) + eps) >= 2.10  and  sustained_DutyCycle < 0.50
    """
    return rms_crest_factor >= 2.10 and sustained_duty_cycle < 0.50


def classify_vocable_category(word: str) -> Optional[str]:
    """Classify a word or compound expression (e.g. 'Shoo-be-doo', 'Rat-a-tat', 'Sha-la-la-la')
    into one of seven musical-vocable categories, or return None if it is a lexical word.
    """
    clean = normalize_text_for_phonetic_matching(word)
    if not clean:
        return "pure_melismatic"
    if clean in VALID_LEXICAL_WORDS:
        return None

    # 1. Direct match against the complete normalized word.
    for category, pattern in VOCABLE_CATEGORY_PATTERNS.items():
        if pattern.match(clean):
            return category

    # 2. If hyphenated (e.g. 'shoo-be-doo', 'bop-ba-doo-wop', 'rat-a-tat'), evaluate the subtokens.
    raw_tokens = [
        normalize_text_for_phonetic_matching(tok)
        for tok in re.split(r"[\-\s_]+", word.strip())
        if normalize_text_for_phonetic_matching(tok)
    ]
    if len(raw_tokens) >= 2:
        matched_cats = []
        for tok in raw_tokens:
            if tok in VALID_LEXICAL_WORDS:
                continue
            tok_cat = None
            for category, pattern in VOCABLE_CATEGORY_PATTERNS.items():
                if pattern.match(tok):
                    tok_cat = category
                    break
            if tok_cat:
                matched_cats.append(tok_cat)
        if len(matched_cats) >= max(1, len(raw_tokens) - 1):
            return matched_cats[0]

    # 3. Mathematical NLP evaluation (Shannon entropy + bigram reduplication + CV Markov chain + OOV morphology).
    if len(clean) >= 4:
        h_char, r_redup = compute_phonotactic_entropy_and_reduplication(clean)
        p_cv, has_morph = compute_markov_cv_periodicity_and_morphology(clean)
        if not has_morph:
            if h_char < 1.15:
                return "pure_melismatic"
            if r_redup >= 0.50 or (r_redup >= 0.38 and p_cv >= 0.75):
                return "pop_rock_chorus"

    return None


def is_scat_or_adlib_pattern(word: str) -> bool:
    """Detect mathematically and phonotactically whether a word is onomatopoeia,
    a classified non-lexical vocable, an expressive interjection, humming, or scat.
    """
    return classify_vocable_category(word) is not None


def classify_onomatopoeia_acoustics(
    word: str,
    v_mask_mean: float = 0.0,
    pitch_std_st: float = 0.5,
    spectral_flatness_mean: float = 0.2,
    rms_max: float = 0.05,
    noise_gate: float = 0.01,
    r_boca_mean: float = 1.5,
    in_reference_lyrics: bool = True,
    duration_sec: float = 0.20,
    f0_conf_mean: Optional[float] = None,
    rms_mean: Optional[float] = None,
    delta_mfcc_mean: Optional[float] = None,
    spectral_centroid_mean: Optional[float] = None,
    rms_crest_factor: Optional[float] = None,
    rms_cv: Optional[float] = None,
) -> str:
    """Tri-modal mathematical-acoustic classifier for non-lexical vocables and scat:
      - 'normal'   : Not a non-lexical vocable, or a sung melodic vocable (pop/rock chorus 'Sha-la-la',
                     melismatic vowels 'Whoa-oh-oh', in-lyrics humming 'Mmmm' with C < 1000 Hz,
                     or pitched brass/bass with V_mask >= 0.40, sigma_F0 <= 0.90 st, and stationary ||Delta MFCC||_2).
      - 'freestyle': Percussion/drum/scratch imitation ('Rat-a-tat', 'Tss-tss', 'Chika-chika'),
                     urban ad-lib ('Skrrt', 'Brrr', 'Pow', 'Wepa'), or rhythmic nonsense vocables with fast
                     transients (T_crest >= 2.10) or high cepstral flux (||Delta MFCC||_2 >= 18.0) (-> note 'F').
      - 'purge'    : Sigh/noise or closed-mouth humming (C < 1000 Hz) absent from lyrics.txt.
    """
    category = classify_vocable_category(word)
    eff_v_mask = f0_conf_mean if f0_conf_mean is not None and v_mask_mean == 0.0 else v_mask_mean
    eff_rms = rms_mean if rms_mean is not None else rms_max
    has_active_energy = eff_rms >= (noise_gate * 1.25)

    # Formula 2: Language-independent acoustic detection of closed-mouth humming (C < 1000 Hz).
    is_closed_mouth_hum = False
    if spectral_centroid_mean is not None:
        is_closed_mouth_hum = detect_closed_mouth_humming_acoustics(
            spectral_centroid_mean=spectral_centroid_mean,
            f0_conf_mean=eff_v_mask,
            rms_cv=rms_cv if rms_cv is not None else 0.25,
        )
        if is_closed_mouth_hum and not in_reference_lyrics:
            return "purge"

    if category is None:
        return "normal"

    if not has_active_energy or (not in_reference_lyrics and r_boca_mean < 1.1 and not is_closed_mouth_hum):
        return "purge"

    # Acoustic-taxonomic rule 1: Drum/snare/scratch imitations ('rat-a-tat', 'tss-tss', 'chika-chika')
    # are inherently percussive/unpitched -> always freestyle ('F') when active energy is present.
    if category == "instrument_percussion_scratch":
        return "freestyle"

    # Acoustic-taxonomic rule 2: Mel cepstral flux (||Delta MFCC||_2) and envelope transients (T_crest).
    is_rapid_cepstral_articulation = delta_mfcc_mean is not None and delta_mfcc_mean >= 18.0
    is_rhythmic_transient = (
        rms_crest_factor is not None
        and detect_rhythmic_transient_envelope(rms_crest_factor=rms_crest_factor)
    )

    # Case 1A: Explicit melodic humming in lyrics.txt ('Mmmm') with a closed mouth (C < 1000 Hz) and stable pitch.
    if is_closed_mouth_hum and in_reference_lyrics and pitch_std_st <= 0.90 and not is_rhythmic_transient:
        return "normal"

    # Case 1B: Sung melodic vocable with an open mouth (e.g. 'Sha-la-la', 'Whoa-oh-oh', 'Pa-ra-pa-pam').
    if (
        eff_v_mask >= 0.40
        and pitch_std_st <= 0.90
        and spectral_flatness_mean < 0.25
        and r_boca_mean >= 1.3
        and not is_rapid_cepstral_articulation
        and not is_rhythmic_transient
        and (in_reference_lyrics or duration_sec >= 0.25)
    ):
        return "normal"

    # Case 2: Percussive vocable, urban ad-lib, or transient-rich nonsense vocable -> freestyle note ('F').
    if in_reference_lyrics or has_active_energy:
        return "freestyle"

    return "purge"


def _get_segment_word(segment: Union[Dict[str, Any], TranscribedData, Any]) -> str:
    """Get a segment's word from either a TranscribedData object or a dictionary."""
    if isinstance(segment, TranscribedData):
        return segment.word
    if isinstance(segment, dict):
        return segment.get("word", "")
    return getattr(segment, "word", str(segment))


def filter_intro_adlibs(
    whisper_segments: List[Union[Dict[str, Any], TranscribedData, Any]],
    target_first_words: List[str],
    similarity_threshold: float = 0.45,
) -> Tuple[List[Union[Dict[str, Any], TranscribedData, Any]], List[Union[Dict[str, Any], TranscribedData, Any]]]:
    """Discard and quarantine initial Whisper audio segments (e.g. 'Ahhh')
    that do not match the opening lyrics phonetically or at the character level.

    If the official reference lyrics (target_first_words) explicitly begin with an
    interjection or onomatopoeia (best_sim >= 0.85), preserve it and anchor to it immediately.
    """
    if not whisper_segments or not target_first_words:
        return whisper_segments, []

    reference_candidates = [
        normalize_text_for_phonetic_matching(w)
        for w in target_first_words[:3]
        if normalize_text_for_phonetic_matching(w)
    ]

    if not reference_candidates:
        return whisper_segments, []

    anchor_idx = None
    quarantined = []

    for i, seg in enumerate(whisper_segments):
        raw_word = _get_segment_word(seg)
        clean_whisper = normalize_text_for_phonetic_matching(raw_word)

        if not clean_whisper:
            quarantined.append(seg)
            continue

        best_sim = max(
            (character_level_similarity(clean_whisper, target_cand) for target_cand in reference_candidates),
            default=0.0,
        )

        # If it matches the first word in lyrics.txt exactly/closely (best_sim >= 0.85),
        # or exceeds the threshold without being spontaneous humming absent from the lyrics, anchor here.
        if best_sim >= 0.85 or (best_sim >= similarity_threshold and not is_scat_or_adlib_pattern(raw_word)):
            anchor_idx = i
            break
        else:
            if isinstance(seg, dict):
                seg["is_vocablo"] = True
                seg["adlib_rejected"] = True
                seg["rejection_reason"] = f"Similitud insuficiente ({best_sim:.2f}) con inicio lírico {reference_candidates}"
            quarantined.append(seg)

    if anchor_idx is None:
        return whisper_segments, []

    return whisper_segments[anchor_idx:], quarantined


def fuzzy_lyric_matcher(
    whisper_segments: List[Union[Dict[str, Any], TranscribedData, Any]],
    real_lyrics_words: List[str],
    similarity_threshold: float = 0.45,
) -> Dict[str, Any]:
    """Cross-check Whisper's acoustic and phonetic output against the words in lyrics.txt.

    Apply character-level fuzzy matching and reject initial ad-libs.

    Returns:
        Dictionary containing filtered segments, quarantined ad-libs, the initial anchor index,
        and alignment metrics.
    """
    filtered_segments, quarantined = filter_intro_adlibs(
        whisper_segments, real_lyrics_words, similarity_threshold=similarity_threshold
    )

    anchor_word = _get_segment_word(filtered_segments[0]) if filtered_segments else None
    first_lyric = real_lyrics_words[0] if real_lyrics_words else None

    return {
        "filtered_segments": filtered_segments,
        "quarantined_adlibs": quarantined,
        "anchor_word": anchor_word,
        "first_target_lyric": first_lyric,
        "adlib_count": len(quarantined),
    }


def purge_instrumental_scat_segments(
    whisper_segments: List[Union[Dict[str, Any], TranscribedData, Any]],
    target_lyrics_words: List[str],
) -> Tuple[List[Union[Dict[str, Any], TranscribedData, Any]], List[Union[Dict[str, Any], TranscribedData, Any]]]:
    """Discard segments corresponding to humming, scat, or instrumental hallucinations (e.g. 'Tararara')
    when those terms do not explicitly appear in the reference lyrics.
    """
    if not whisper_segments:
        return [], []

    clean_target_set = {
        normalize_text_for_phonetic_matching(w)
        for w in target_lyrics_words
        if normalize_text_for_phonetic_matching(w)
    }

    retained = []
    purged = []

    for seg in whisper_segments:
        word = _get_segment_word(seg)
        clean_w = normalize_text_for_phonetic_matching(word)
        if is_scat_or_adlib_pattern(word) and clean_w not in clean_target_set:
            purged.append(seg)
        else:
            retained.append(seg)

    return retained, purged
