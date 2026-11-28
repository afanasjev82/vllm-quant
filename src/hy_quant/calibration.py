"""Language codes and reusable calibration profiles.

Calibration data should look like the traffic the model will actually serve. For
these translation models that means short, multilingual prompts in the model's own
instruction format -- not English chat transcripts. A profile captures that recipe
once (dataset, language pairs, prompt) so each catalog entry only references it::

    [calibration]
    profile = "opus-100-translation"
    num_samples = 8192          # optional overrides

Profiles live in ``calibration/profiles/<name>.toml`` and are committed alongside
the catalog. A recipe may also declare ``[[calibration.pairs]]`` inline instead.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .errors import HyQuantError
from .paths import calibration_profiles_dir

# ISO 639-1 code -> English language name, covering every code that appears in
# Helsinki-NLP/opus-100. The prompt uses full language names, matching the model
# cards published by Tencent.
LANGUAGE_NAMES: dict[str, str] = {
    "af": "Afrikaans",
    "am": "Amharic",
    "an": "Aragonese",
    "ar": "Arabic",
    "as": "Assamese",
    "az": "Azerbaijani",
    "be": "Belarusian",
    "bg": "Bulgarian",
    "bn": "Bengali",
    "br": "Breton",
    "bs": "Bosnian",
    "ca": "Catalan",
    "cs": "Czech",
    "cy": "Welsh",
    "da": "Danish",
    "de": "German",
    "dz": "Dzongkha",
    "el": "Greek",
    "en": "English",
    "eo": "Esperanto",
    "es": "Spanish",
    "et": "Estonian",
    "eu": "Basque",
    "fa": "Persian",
    "fi": "Finnish",
    "fr": "French",
    "fy": "Western Frisian",
    "ga": "Irish",
    "gd": "Scottish Gaelic",
    "gl": "Galician",
    "gu": "Gujarati",
    "ha": "Hausa",
    "he": "Hebrew",
    "hi": "Hindi",
    "hr": "Croatian",
    "hu": "Hungarian",
    "hy": "Armenian",
    "id": "Indonesian",
    "ig": "Igbo",
    "is": "Icelandic",
    "it": "Italian",
    "ja": "Japanese",
    "ka": "Georgian",
    "kk": "Kazakh",
    "km": "Khmer",
    "kn": "Kannada",
    "ko": "Korean",
    "ku": "Kurdish",
    "ky": "Kyrgyz",
    "li": "Limburgish",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "mg": "Malagasy",
    "mk": "Macedonian",
    "ml": "Malayalam",
    "mn": "Mongolian",
    "mr": "Marathi",
    "ms": "Malay",
    "mt": "Maltese",
    "my": "Burmese",
    "nb": "Norwegian",
    "ne": "Nepali",
    "nl": "Dutch",
    "nn": "Norwegian Nynorsk",
    "no": "Norwegian",
    "oc": "Occitan",
    "or": "Odia",
    "pa": "Punjabi",
    "pl": "Polish",
    "ps": "Pashto",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "rw": "Kinyarwanda",
    "se": "Northern Sami",
    "sh": "Serbo-Croatian",
    "si": "Sinhala",
    "sk": "Slovak",
    "sl": "Slovenian",
    "sq": "Albanian",
    "sr": "Serbian",
    "sv": "Swedish",
    "ta": "Tamil",
    "te": "Telugu",
    "tg": "Tajik",
    "th": "Thai",
    "tk": "Turkmen",
    "tr": "Turkish",
    "tt": "Tatar",
    "ug": "Uyghur",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "uz": "Uzbek",
    "vi": "Vietnamese",
    "wa": "Walloon",
    "xh": "Xhosa",
    "yi": "Yiddish",
    "yo": "Yoruba",
    "zh": "Chinese",
    "zu": "Zulu",
}


def language_name(code: str) -> str:
    """English name for an ISO 639-1 code; the code itself when unknown."""
    return LANGUAGE_NAMES.get(code.lower(), code)


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PairSpec:
    """One translation pair from a ``{"translation": {src: ..., tgt: ...}}`` dataset."""

    config: str
    """Dataset config name, e.g. ``de-en``."""

    bidirectional: bool = True
    """Also emit the reverse direction (target -> source)."""

    @property
    def codes(self) -> tuple[str, str]:
        if "-" not in self.config:
            raise HyQuantError(f"pair config {self.config!r} must look like 'src-tgt'")
        source, target = self.config.split("-", 1)
        return source, target

    @property
    def directions(self) -> list[tuple[str, str]]:
        """``[(source_code, target_code), ...]`` -- both ways when bidirectional."""
        source, target = self.codes
        return [(source, target), (target, source)] if self.bidirectional else [(source, target)]

    def describe(self) -> str:
        return ", ".join(f"{language_name(s)}->{language_name(t)}" for s, t in self.directions)


@dataclass(frozen=True)
class Profile:
    name: str
    path: Path
    dataset: str
    split: str
    prompt: str
    num_samples: int
    max_seq_length: int
    concatenate_data: bool
    pairs: tuple[PairSpec, ...] = field(default_factory=tuple)

    @property
    def direction_count(self) -> int:
        return sum(len(pair.directions) for pair in self.pairs)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _positive_int(raw: dict, key: str, where: str, default: int) -> int:
    value = raw.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise HyQuantError(f"{where}: {key!r} must be a positive integer")
    return value


def load_profile(name: str, directory: Path | None = None) -> Profile:
    """Load ``calibration/profiles/<name>.toml``."""
    base = Path(directory) if directory is not None else calibration_profiles_dir()
    path = base / f"{name}.toml"
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        available = sorted(p.stem for p in base.glob("*.toml")) if base.is_dir() else []
        raise HyQuantError(
            f"calibration profile {name!r} not found in {base}; available: {', '.join(available) or 'none'}"
        ) from None
    except tomllib.TOMLDecodeError as exc:
        raise HyQuantError(f"{path}: invalid TOML: {exc}") from None

    where = f"calibration/profiles/{path.name}"
    unknown = set(raw) - {"dataset", "split", "prompt", "num_samples", "max_seq_length", "concatenate_data", "pairs"}
    if unknown:
        raise HyQuantError(f"{where}: unknown key(s) {sorted(unknown)}")

    prompt = raw.get("prompt")
    if not isinstance(prompt, str) or "{source_text}" not in prompt or "{target_lang}" not in prompt:
        raise HyQuantError(f"{where}: 'prompt' must be a string containing both {{source_text}} and {{target_lang}}")

    pairs = []
    for index, pair_raw in enumerate(raw.get("pairs") or []):
        if not isinstance(pair_raw, dict):
            raise HyQuantError(f"{where}: [[pairs]] entry {index} must be a table")
        unknown_pair = set(pair_raw) - {"config", "bidirectional"}
        if unknown_pair:
            raise HyQuantError(f"{where}: [[pairs]] entry {index} has unknown key(s) {sorted(unknown_pair)}")
        config = pair_raw.get("config")
        if not isinstance(config, str) or "-" not in config:
            raise HyQuantError(f"{where}: [[pairs]] entry {index} needs config = 'src-tgt'")
        pairs.append(PairSpec(config=config, bidirectional=bool(pair_raw.get("bidirectional", True))))
    if not pairs:
        raise HyQuantError(f"{where}: at least one [[pairs]] entry is required")

    return Profile(
        name=name,
        path=path,
        dataset=raw.get("dataset", ""),
        split=raw.get("split", "train"),
        prompt=prompt,
        num_samples=_positive_int(raw, "num_samples", where, 4096),
        max_seq_length=_positive_int(raw, "max_seq_length", where, 2048),
        concatenate_data=bool(raw.get("concatenate_data", True)),
        pairs=tuple(pairs),
    )


def rows_per_direction(profile: Profile, num_samples: int) -> int:
    """Rows to read per direction so the total lands near ``num_samples``."""
    directions = max(profile.direction_count, 1)
    return max(1, math.ceil(num_samples / directions))
