"""Model-card rendering.

Each output has one Markdown template in ``cards/<slug>-<scheme>.md`` written in
plain prose, with ``${dotted.key}`` placeholders filled from the recipe. Templates
own all the wording (including the deployment command, which is hardware-specific
and therefore not derivable from metadata); the recipe owns the facts.

Placeholders are lowercase (``${model.id}``, ``${scheme.summary}``). Anything that
does not look like a placeholder — ``$``, ``${UPPER_CASE}`` shell variables such as
``${CUTE_DSL_ARCH}``, JSON braces — is copied through verbatim, so deployment
snippets can be written naturally. Unknown *lowercase* placeholders are an error,
which catches typos in a template.
"""

from __future__ import annotations

import re
from pathlib import Path

from .errors import HyQuantError
from .recipes import Recipe, card_template_path
from .schemes import Scheme

_PLACEHOLDER = re.compile(r"\$\{([a-z][a-z0-9_.]*)\}")


def build_context(recipe: Recipe, scheme: Scheme, models_root: Path) -> dict[str, str]:
    """Every placeholder a card template may use."""
    model = recipe.model
    calibration = recipe.calibration
    card = recipe.card_for(scheme)
    if card is None:
        raise HyQuantError(f"{recipe.path.name}: no [cards.{scheme.name}] section")

    if model.active_params:
        size = f"{model.params} ({model.active_params})"
    else:
        size = model.params

    tags = "".join(f"  - {tag}\n" for tag in card.tags).rstrip("\n")
    output_dir = recipe.output_dir(scheme, models_root)

    return {
        "model.id": model.id,
        "model.name": model.name,
        "model.family": model.family,
        "model.architecture": model.architecture,
        "model.params": model.params,
        "model.active_params": model.active_params,
        "model.size": size,
        "model.license": model.license,
        "scheme.name": scheme.name,
        "scheme.title": scheme.title,
        "scheme.summary": scheme.summary,
        "scheme.scheme_id": scheme.scheme_id,
        "quant.ignore": ", ".join(f"`{pattern}`" for pattern in recipe.quant.ignore) or "none",
        "quant.pipeline": recipe.quant.pipeline or "independent",
        "calibration.dataset": calibration.dataset,
        "calibration.split": calibration.split,
        "calibration.num_samples": str(calibration.num_samples),
        "calibration.max_seq_length": str(calibration.max_seq_length),
        "card.repo": card.repo,
        "card.author": card.author,
        "card.tags": tags,
        "output.name": output_dir.name,
        "output.dir": str(output_dir),
        "command": f"hy-quant convert {recipe.slug} --scheme {scheme.name}",
    }


def render(recipe: Recipe, scheme: Scheme, *, models_root: Path, cards_root: Path | None = None) -> str:
    """Render the model card for ``recipe`` x ``scheme`` and return it as text."""
    template_path = card_template_path(recipe, scheme, cards_root)
    try:
        template_text = template_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        siblings = sorted(path.name for path in template_path.parent.glob("*.md")) if template_path.parent.is_dir() else []
        raise HyQuantError(
            f"card template not found: {template_path}\n"
            f"available templates: {', '.join(siblings) or 'none'}"
        ) from None

    context = build_context(recipe, scheme, models_root)
    rendered = _PLACEHOLDER.sub(lambda match: context.get(match.group(1), match.group(0)), template_text)

    unknown = sorted({match.group(1) for match in _PLACEHOLDER.finditer(rendered)})
    if unknown:
        raise HyQuantError(
            f"{template_path.name}: unknown placeholder(s) {unknown}; "
            f"available keys: {', '.join(sorted(context))}"
        )
    if not rendered.lstrip().startswith(("---", "#")):
        raise HyQuantError(f"{template_path.name}: template does not start with Markdown front matter or a heading")
    return rendered


def write_card(
    recipe: Recipe,
    scheme: Scheme,
    destination: Path | str,
    *,
    models_root: Path,
    cards_root: Path | None = None,
) -> Path:
    """Render the model card into ``destination`` (usually ``<output>/README.md``)."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render(recipe, scheme, models_root=models_root, cards_root=cards_root), encoding="utf-8")
    return destination


def card_destination(recipe: Recipe, scheme: Scheme, models_root: Path) -> Path:
    """Where a rendered card belongs: next to the converted weights."""
    return recipe.output_dir(scheme, models_root) / "README.md"
