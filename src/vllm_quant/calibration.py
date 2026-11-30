"""Calibration data: shared profiles, the ``[calibration]`` schema and the row builder.

Calibration data should look like the traffic the model will actually serve. For
these translation models that means multilingual requests in the model's own chat
format, *including the translation the model is expected to write*: at serving
time nearly every decode step happens in the assistant turn, so rows that stop at
the prompt leave that whole region uncalibrated. A profile captures the recipe
once (dataset, language pairs, prompt) so each catalog entry only references it::

    [calibration]
    profile = "opus-100-translation"
    num_samples = 4096          # optional overrides

Profiles live in ``calibration/profiles/<name>.toml`` and are committed alongside
the catalog. A recipe may also declare ``[[calibration.pairs]]`` inline instead.

Everything here needs only ``datasets`` and a tokenizer -- never model weights or
a GPU -- so ``vllm-quant calibration <slug>`` can show the exact set a conversion
would use. Heavy imports stay inside functions to keep the metadata commands fast.
"""

from __future__ import annotations

import hashlib
import random
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import VllmQuantError
from .paths import calibration_profiles_dir, project_root

SEED = 42
"""Row sampling and ordering are seeded, so a rebuild reproduces the same set."""

BUILDER_VERSION = 2
"""Bumped whenever row selection, rendering or packing changes what a recipe produces."""

_OVERSAMPLE = 3
"""Candidates drawn per wanted row, leaving room for the rows that get skipped."""

_MAX_SIDE_CHARS = 1000
"""Longer sides are scraped page dumps, not sentences; one of them can fill a whole block."""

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
            raise VllmQuantError(f"pair config {self.config!r} must look like 'src-tgt'")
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
    include_reference: bool
    revision: str | None = None
    pairs: tuple[PairSpec, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CalibrationSpec:
    """The resolved ``[calibration]`` table of one recipe (profile + overrides)."""

    dataset: str | None = None
    """Hub dataset id, or ``None`` when a local ``path`` is used instead."""

    revision: str | None = None
    """Dataset commit to pin, so a later edit of the Hub dataset cannot change the set."""

    path: str | None = None
    """Local JSON/JSONL calibration file (relative to the project root)."""

    split: str = "train_sft"
    text_column: str = "text"
    """Column holding raw text; a ``messages`` column is chat-template formatted instead."""

    num_samples: int = 256
    """Rows to build. With ``[[pairs]]`` they are spread evenly over the directions."""

    max_seq_length: int = 2048

    concatenate_data: bool = False
    """Pack whole rows into blocks of up to ``max_seq_length`` tokens."""

    prompt: str | None = None
    """Instruction template with ``{source_text}`` and ``{target_lang}``, applied per pair."""

    include_reference: bool = True
    """With ``[[pairs]]``: append the reference translation as the assistant turn."""

    pairs: tuple[PairSpec, ...] = ()
    """Translation pairs to mix; empty for a plain text/messages dataset."""

    profile: str | None = None
    """Name of the ``calibration/profiles/<name>.toml`` this spec came from."""

    @property
    def direction_count(self) -> int:
        return sum(len(pair.directions) for pair in self.pairs)

    @property
    def source(self) -> str:
        if self.path:
            return self.path
        if self.pairs:
            return f"{self.dataset} [{self.split}] · {len(self.pairs)} pairs / {self.direction_count} directions"
        return f"{self.dataset} [{self.split}]"

    def signature(self) -> dict[str, object]:
        """Every recipe setting that decides the calibration set, as plain JSON.

        Stored next to converted weights (``calibration.json``) and compared with
        the recipe later, to tell whether a checkpoint still matches its recipe.
        """
        return {
            "builder": BUILDER_VERSION,
            "seed": SEED,
            "dataset": self.dataset,
            "revision": self.revision,
            "path": self.path,
            "split": self.split,
            "text_column": self.text_column,
            "num_samples": self.num_samples,
            "max_seq_length": self.max_seq_length,
            "concatenate_data": self.concatenate_data,
            "prompt": self.prompt,
            "include_reference": self.include_reference,
            "pairs": [[pair.config, pair.bidirectional] for pair in self.pairs],
        }


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def parse_pairs(raw: object, where: str) -> tuple[PairSpec, ...]:
    """Validate a ``[[pairs]]`` array from a profile or a recipe."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise VllmQuantError(f"{where}: [[pairs]] must be an array of tables")
    pairs = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise VllmQuantError(f"{where}: [[pairs]] entry {index} must be a table")
        unknown = set(entry) - {"config", "bidirectional"}
        if unknown:
            raise VllmQuantError(f"{where}: [[pairs]] entry {index} has unknown key(s) {sorted(unknown)}")
        config = entry.get("config")
        if not isinstance(config, str) or "-" not in config:
            raise VllmQuantError(f"{where}: [[pairs]] entry {index} needs config = 'src-tgt'")
        bidirectional = entry.get("bidirectional", True)
        if not isinstance(bidirectional, bool):
            raise VllmQuantError(f"{where}: [[pairs]] entry {index}: 'bidirectional' must be true or false")
        pairs.append(PairSpec(config=config, bidirectional=bidirectional))
    return tuple(pairs)


def check_prompt(prompt: object, where: str) -> str:
    """A pair prompt must be a string carrying both placeholders."""
    if not isinstance(prompt, str) or "{source_text}" not in prompt or "{target_lang}" not in prompt:
        raise VllmQuantError(f"{where}: 'prompt' must be a string containing both {{source_text}} and {{target_lang}}")
    return prompt


def _positive_int(raw: dict, key: str, where: str, default: int) -> int:
    value = raw.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise VllmQuantError(f"{where}: {key!r} must be a positive integer")
    return value


def _flag(raw: dict, key: str, where: str, default: bool) -> bool:
    value = raw.get(key, default)
    if not isinstance(value, bool):
        raise VllmQuantError(f"{where}: {key!r} must be true or false")
    return value


def _text(raw: dict, key: str, where: str, default: str | None = None) -> str:
    value = raw.get(key, default)
    if not isinstance(value, str) or not value:
        raise VllmQuantError(f"{where}: {key!r} must be a non-empty string")
    return value


_PROFILE_KEYS = {
    "dataset",
    "revision",
    "split",
    "prompt",
    "num_samples",
    "max_seq_length",
    "concatenate_data",
    "include_reference",
    "pairs",
}


def load_profile(name: str, directory: Path | None = None) -> Profile:
    """Load ``calibration/profiles/<name>.toml``."""
    base = Path(directory) if directory is not None else calibration_profiles_dir()
    path = base / f"{name}.toml"
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        available = sorted(p.stem for p in base.glob("*.toml")) if base.is_dir() else []
        raise VllmQuantError(
            f"calibration profile {name!r} not found in {base}; available: {', '.join(available) or 'none'}"
        ) from None
    except tomllib.TOMLDecodeError as exc:
        raise VllmQuantError(f"{path}: invalid TOML: {exc}") from None

    where = f"calibration/profiles/{path.name}"
    unknown = set(raw) - _PROFILE_KEYS
    if unknown:
        raise VllmQuantError(f"{where}: unknown key(s) {sorted(unknown)}")

    pairs = parse_pairs(raw.get("pairs"), where)
    if not pairs:
        raise VllmQuantError(f"{where}: at least one [[pairs]] entry is required")

    return Profile(
        name=name,
        path=path,
        dataset=_text(raw, "dataset", where),
        split=_text(raw, "split", where, "train"),
        prompt=check_prompt(raw.get("prompt"), where),
        num_samples=_positive_int(raw, "num_samples", where, 4096),
        max_seq_length=_positive_int(raw, "max_seq_length", where, 2048),
        concatenate_data=_flag(raw, "concatenate_data", where, True),
        include_reference=_flag(raw, "include_reference", where, True),
        revision=_text(raw, "revision", where) if "revision" in raw else None,
        pairs=pairs,
    )


# --------------------------------------------------------------------------- #
# Rows
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PairRow:
    """One translation request: a source sentence and its reference translation."""

    source_lang: str
    target_lang: str
    source_text: str
    reference: str

    @property
    def direction(self) -> str:
        return f"{self.source_lang}->{self.target_lang}"


def load_pair_rows(spec: CalibrationSpec) -> list[PairRow]:
    """Draw ``spec.num_samples`` requests, spread evenly over every direction.

    Three properties matter for calibration and are easy to get wrong:

    * rows are sampled across the whole split -- the head of several opus-100
      configs is one-line dialogue, far shorter than the split average;
    * within a language pair a sentence is used once, in one direction, so the
      two directions of a config do not spend the budget on the same sentences;
    * rows that are not a translation request are skipped and replaced: a blank
      side, a "translation" identical to its source, a repeated sentence, or a
      scraped page dump longer than ``_MAX_SIDE_CHARS``.
    """
    from datasets import load_dataset

    # Spread num_samples over the directions; the first few get one extra row
    # when it does not divide evenly.
    base, extra = divmod(spec.num_samples, max(spec.direction_count, 1))
    quotas = iter(base + (index < extra) for index in range(spec.direction_count))

    rows: list[PairRow] = []
    for pair in spec.pairs:
        quota = [(direction, next(quotas)) for direction in pair.directions]
        # Interleave the directions so consecutive sampled rows alternate.
        turns = range(max(count for _, count in quota))
        slots = [direction for turn in turns for direction, count in quota if turn < count]
        if not slots:
            continue
        try:
            split = load_dataset(str(spec.dataset), pair.config, split=spec.split, revision=spec.revision)
        except Exception as exc:  # noqa: BLE001 - surfaced as one readable error
            raise VllmQuantError(
                f"{spec.dataset}: could not load config {pair.config!r} "
                f"(split {spec.split!r}): {type(exc).__name__}: {exc}"
            ) from exc
        if "translation" not in split.column_names:
            raise VllmQuantError(
                f"{spec.dataset}/{pair.config}: expected a 'translation' column for [[pairs]], "
                f"got {split.column_names}"
            )

        sampler = random.Random(f"{SEED}:{pair.config}")
        candidates = sampler.sample(range(len(split)), k=min(len(split), _OVERSAMPLE * len(slots)))
        seen: set[str] = set()
        taken = 0
        for record in split.select(candidates):
            source_lang, target_lang = slots[taken]
            translation = record["translation"]
            source_text = translation.get(source_lang) or ""
            reference = translation.get(target_lang) or ""
            if (
                not source_text.strip()
                or not reference.strip()
                or source_text.strip() == reference.strip()
                or max(len(source_text), len(reference)) > _MAX_SIDE_CHARS
                or source_text in seen
                or reference in seen
            ):
                continue
            seen.update((source_text, reference))
            rows.append(PairRow(source_lang, target_lang, source_text, reference))
            taken += 1
            if taken == len(slots):
                break
        if taken < len(slots):
            raise VllmQuantError(
                f"{spec.dataset}/{pair.config}: only {taken} usable rows among {len(candidates)} sampled "
                f"from split {spec.split!r} ({len(split)} rows), {len(slots)} needed; "
                f"too many rows of this config are blank, untranslated or repeated - drop the pair"
            )

    random.Random(SEED).shuffle(rows)
    return rows


def _close_turn(tokenizer, text: str) -> str:
    """End a finished exchange with the end-of-sequence token.

    Some templates (hy_v3) only close the final assistant turn in training mode,
    yet that token is exactly what the model emits when it is done.
    """
    eos = tokenizer.eos_token or ""
    return text if not eos or text.rstrip().endswith(eos) else text + eos


def render_row(tokenizer, prompt: str, target_lang: str, source_text: str, reference: str | None = None) -> str:
    """Render one request in the model's chat format.

    With a ``reference`` the row is a complete exchange -- prompt, translation and
    end-of-sequence token -- which is what the model produces at serving time.
    Without one it stops where generation would start.
    """
    # Not str.format: source sentences and prompts may contain literal braces.
    content = prompt.replace("{target_lang}", target_lang).replace("{source_text}", source_text)
    messages = [{"role": "user", "content": content}]
    if reference is None:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    messages.append({"role": "assistant", "content": reference})
    return _close_turn(tokenizer, tokenizer.apply_chat_template(messages, tokenize=False))


def _load_text_rows(spec: CalibrationSpec, tokenizer) -> tuple[list[str], bool]:
    """Rows of a plain dataset, and whether they are already chat-template formatted."""
    from datasets import load_dataset

    if spec.path:
        source = str((project_root() / spec.path).resolve())
        dataset = load_dataset("json", data_files=source, split="train")
        dataset = dataset.select(range(min(len(dataset), spec.num_samples)))
    else:
        split = f"{spec.split}[:{spec.num_samples}]"
        dataset = load_dataset(str(spec.dataset), split=split, revision=spec.revision)

    if "messages" in dataset.column_names:
        texts = []
        for messages in dataset["messages"]:
            text = tokenizer.apply_chat_template(messages, tokenize=False)
            finished = bool(messages) and messages[-1].get("role") == "assistant"
            texts.append(_close_turn(tokenizer, text) if finished else text)
        return texts, True
    if spec.text_column not in dataset.column_names:
        raise VllmQuantError(
            f"{spec.source}: no {spec.text_column!r} or 'messages' column "
            f"({dataset.column_names}); set [calibration] text_column to the column holding raw text"
        )
    return [str(text) for text in dataset[spec.text_column]], False


def pack_rows(rows: list[list[int]], max_seq_length: int) -> list[list[int]]:
    """Pack tokenized rows into blocks of at most ``max_seq_length`` tokens.

    Rows are never split and nothing is dropped: a block is closed as soon as the
    next row would not fit, so every block begins at the start of a request, the
    way a served request does. A single row longer than the limit is truncated.
    """
    blocks: list[list[int]] = []
    current: list[int] = []
    for row in rows:
        row = row[:max_seq_length]
        if current and len(current) + len(row) > max_seq_length:
            blocks.append(current)
            current = []
        current = current + row
    if current:
        blocks.append(current)
    return blocks


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CalibrationSet:
    """A built calibration set: the rendered rows and the dataset for ``oneshot``."""

    texts: list[str]
    """One rendered row per sample, before tokenization."""

    dataset: Any
    """Tokenized ``datasets.Dataset`` (``input_ids`` / ``attention_mask``), one sequence per entry."""

    tokens: int
    packed: bool
    truncated: int = 0
    """Rows longer than ``max_seq_length``, cut short (and so missing their ending)."""

    directions: dict[str, int] = field(default_factory=dict)
    """Rows per ``src->tgt`` direction; empty for plain text/messages data."""

    @property
    def sha256(self) -> str:
        """Fingerprint of the rendered rows, in order."""
        return hashlib.sha256("\x1e".join(self.texts).encode("utf-8")).hexdigest()

    @property
    def rows(self) -> int:
        return len(self.texts)

    @property
    def sequences(self) -> int:
        return len(self.dataset)


def build(spec: CalibrationSpec, tokenizer) -> CalibrationSet:
    """Build the calibration set for ``spec``; needs a tokenizer, never the model.

    The dataset is tokenized here rather than by llm-compressor, which accepts an
    ``input_ids`` dataset as is. That keeps packing under our control (llm-compressor
    cuts rows at block boundaries and drops each batch's tail) and avoids a second
    BOS on rows that already carry the chat template's special tokens.
    """
    from datasets import Dataset

    directions: dict[str, int] = {}
    if spec.pairs:
        rows = load_pair_rows(spec)
        directions = dict(sorted(Counter(row.direction for row in rows).items()))
        texts = [
            render_row(
                tokenizer,
                str(spec.prompt),
                language_name(row.target_lang),
                row.source_text,
                row.reference if spec.include_reference else None,
            )
            for row in rows
        ]
        templated = True
    else:
        texts, templated = _load_text_rows(spec, tokenizer)
    if not texts:
        raise VllmQuantError(f"{spec.source}: produced no calibration rows")

    encoded = tokenizer(texts, add_special_tokens=not templated)["input_ids"]
    truncated = sum(len(ids) > spec.max_seq_length for ids in encoded)
    sequences = [list(ids)[: spec.max_seq_length] for ids in encoded]
    if spec.concatenate_data:
        sequences = pack_rows(sequences, spec.max_seq_length)

    dataset = Dataset.from_dict(
        {"input_ids": sequences, "attention_mask": [[1] * len(sequence) for sequence in sequences]}
    )
    return CalibrationSet(
        texts=texts,
        dataset=dataset,
        tokens=sum(len(sequence) for sequence in sequences),
        packed=spec.concatenate_data,
        truncated=truncated,
        directions=directions,
    )
