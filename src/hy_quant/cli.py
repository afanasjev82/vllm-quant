"""``hy-quant`` command line interface.

    hy-quant list                              # recipe x scheme matrix and status
    hy-quant schemes                           # quantization schemes and their hardware needs
    hy-quant convert hy-mt3-30b-a3b            # all schemes declared by that recipe
    hy-quant convert hy-mt3-30b-a3b -s nvfp4   # one scheme
    hy-quant convert --all --dry-run           # preview everything
    hy-quant upload hy-mt3-30b-a3b -s nvfp4    # push a converted checkpoint to the Hub
    hy-quant card hy-mt3-30b-a3b -s nvfp4      # print a model card without converting
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import __version__, cards, env, paths, publish, quantize
from .errors import HyQuantError
from .recipes import Recipe, find_recipe, load_recipes
from .schemes import SCHEMES, Scheme, resolve_scheme

EPILOG = """\
examples:
  hy-quant list
  hy-quant convert hy-mt3-7b --scheme w4a16
  hy-quant convert hy-mt3-30b-a3b --scheme w4a16 nvfp4
  hy-quant convert --all --dry-run
  hy-quant convert --all --force --num-samples 512
  hy-quant upload hy-mt3-30b-a3b --scheme nvfp4 --dry-run
  hy-quant upload --all --private
  hy-quant card hy-mt3-30b-a3b --scheme nvfp4 --write

converted checkpoints land in models/ (git-ignored); recipes live in recipes/
and model-card templates in cards/. HF_TOKEN is read from the environment or
from .env (see .env.example).
"""


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hy-quant",
        description="Recipe-driven llm-compressor wrapper for Hunyuan Hy-MT translation models.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    recipe_dirs = parser.add_argument_group("directory overrides")
    recipe_dirs.add_argument("--recipes-dir", type=Path, help="where *.toml recipes live (default: recipes/)")
    recipe_dirs.add_argument("--cards-dir", type=Path, help="where *.md card templates live (default: cards/)")
    recipe_dirs.add_argument("--models-dir", type=Path, help="where converted checkpoints go (default: models/)")
    recipe_dirs.add_argument(
        "--env-file",
        type=Path,
        help="environment file to load before doing anything (default: .env; use /dev/null to disable)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    list_parser = subparsers.add_parser(
        "list",
        help="show every recipe, its schemes and whether the output exists",
        description="Show every recipe, its schemes and whether the output exists.",
    )
    list_parser.set_defaults(handler=cmd_list)

    schemes_parser = subparsers.add_parser(
        "schemes",
        help="show the available quantization schemes and their hardware requirements",
        description="Show the available quantization schemes and their hardware requirements.",
    )
    schemes_parser.set_defaults(handler=cmd_schemes)

    convert_parser = subparsers.add_parser(
        "convert",
        help="quantize one or more models",
        description="Quantize one or more models. Existing outputs are skipped unless --force is given.",
    )
    convert_parser.add_argument("recipes", nargs="*", metavar="RECIPE", help="recipe slug(s) or paths to *.toml")
    convert_parser.add_argument(
        "--all", action="store_true", help="convert every recipe in the recipes directory"
    )
    convert_parser.add_argument(
        "-s",
        "--scheme",
        nargs="+",
        metavar="SCHEME",
        help=f"scheme(s) to apply; default: every scheme declared by the recipe. See `hy-quant schemes`.",
    )
    convert_parser.add_argument("--force", action="store_true", help="re-quantize even if weights already exist")
    convert_parser.add_argument(
        "--dry-run", action="store_true", help="print the conversion plan without loading anything"
    )
    convert_parser.add_argument("--num-samples", type=int, help="override the calibration sample count")
    convert_parser.add_argument("--max-seq-length", type=int, help="override the calibration sequence length")
    convert_parser.add_argument(
        "--device-map",
        choices=("none", "cuda", "cpu", "auto", "auto_offload"),
        help="override the recipe's device_map",
    )
    convert_parser.add_argument("--no-card", action="store_true", help="skip writing README.md into the output")
    convert_parser.set_defaults(handler=cmd_convert)

    card_parser = subparsers.add_parser(
        "card",
        help="render a model card without converting",
        description="Render a model card (README.md) for a recipe and scheme.",
    )
    card_parser.add_argument("recipes", nargs="*", metavar="RECIPE", help="recipe slug(s) or paths to *.toml")
    card_parser.add_argument("--all", action="store_true", help="render every card of every recipe")
    card_parser.add_argument("-s", "--scheme", nargs="+", metavar="SCHEME", help="scheme(s); default: all in recipe")
    card_parser.add_argument(
        "--write",
        action="store_true",
        help="write into the output directory instead of printing to stdout",
    )
    card_parser.add_argument("-o", "--output", type=Path, help="write to this exact path (implies --write)")
    card_parser.set_defaults(handler=cmd_card)

    upload_parser = subparsers.add_parser(
        "upload",
        aliases=["publish"],
        help="upload converted checkpoints to the Hugging Face Hub",
        description=(
            "Upload converted checkpoints to the Hugging Face Hub. The target repository comes from the "
            "recipe's [cards.<scheme>] repo, unless --repo or --namespace overrides it. "
            "The token is read from $HF_TOKEN, $HUGGING_FACE_HUB_TOKEN, .env, or a previous `hf login`."
        ),
    )
    upload_parser.add_argument("recipes", nargs="*", metavar="RECIPE", help="recipe slug(s) or paths to *.toml")
    upload_parser.add_argument("--all", action="store_true", help="upload every converted output of every recipe")
    upload_parser.add_argument("-s", "--scheme", nargs="+", metavar="SCHEME", help="scheme(s); default: all in recipe")
    upload_parser.add_argument("--repo", metavar="NAMESPACE/NAME", help="override the repository id")
    upload_parser.add_argument("--namespace", metavar="USER", help="replace the namespace of every repository id")
    upload_parser.add_argument(
        "--private",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="create the repository as private (default: from the recipe, otherwise public)",
    )
    upload_parser.add_argument("--revision", help="branch to push to (default: main)")
    upload_parser.add_argument("--commit-message", help="commit message for the upload")
    upload_parser.add_argument("--create-pr", action="store_true", help="open a pull request instead of pushing")
    upload_parser.add_argument("--dry-run", action="store_true", help="show what would be uploaded, upload nothing")
    upload_parser.set_defaults(handler=cmd_upload)

    return parser


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _models_root(args: argparse.Namespace) -> Path:
    return (args.models_dir or paths.default_models_dir()).resolve()


def _select_recipes(args: argparse.Namespace) -> list[Recipe]:
    if args.all and args.recipes:
        raise HyQuantError("pass either recipe names or --all, not both")
    if args.all:
        return load_recipes(args.recipes_dir)
    if not args.recipes:
        raise HyQuantError("no recipe given; pass a slug, a path to a *.toml file, or --all")
    return [find_recipe(name, args.recipes_dir) for name in args.recipes]


def _select_schemes(recipe: Recipe, requested: list[str] | None) -> list[Scheme]:
    if not requested:
        return list(recipe.schemes)
    schemes = [resolve_scheme(name) for name in requested]
    missing = [scheme.name for scheme in schemes if scheme not in recipe.schemes]
    if missing:
        declared = ", ".join(scheme.name for scheme in recipe.schemes)
        raise HyQuantError(
            f"{recipe.path.name} does not declare scheme(s) {missing}; it supports: {declared}. "
            f"Add the scheme to 'schemes = [...]' (and a [cards.<scheme>] section) to enable it."
        )
    return schemes


def _table(rows: list[tuple[str, ...]], headers: tuple[str, ...]) -> str:
    widths = [max(len(row[i]) for row in rows + [headers]) for i in range(len(headers))]
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(headers, widths)).rstrip()]
    lines.append("  ".join("-" * width for width in widths))
    lines.extend("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows)
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_list(args: argparse.Namespace) -> int:
    models_root = _models_root(args)
    rows: list[tuple[str, ...]] = []
    for recipe in load_recipes(args.recipes_dir):
        for scheme in recipe.schemes:
            output = recipe.output_dir(scheme, models_root)
            status = "done" if quantize.looks_converted(output) else "missing"
            rows.append((recipe.slug, scheme.name, recipe.model.id, str(output.relative_to(Path.cwd())), status))

    print(_table(rows, ("RECIPE", "SCHEME", "BASE MODEL", "OUTPUT", "STATUS")))
    print(f"\n{len(rows)} output(s) · models dir: {models_root}")
    return 0


def cmd_schemes(args: argparse.Namespace) -> int:
    rows = [
        (scheme.name, ", ".join(scheme.aliases) or "-", scheme.title, "Blackwell" if scheme.requires_blackwell else "any")
        for scheme in SCHEMES
    ]
    print(_table(rows, ("SCHEME", "ALIASES", "DESCRIPTION", "GPU")))
    print()
    for scheme in SCHEMES:
        print(f"{scheme.name}: {scheme.summary}\n  output suffix: {scheme.suffix}")
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    recipes = _select_recipes(args)
    models_root = _models_root(args)
    plans = [(recipe, scheme) for recipe in recipes for scheme in _select_schemes(recipe, args.scheme)]

    failures = 0
    for recipe, scheme in plans:
        print(f"== {recipe.slug} · {scheme.name}")
        try:
            quantize.convert(
                recipe,
                scheme,
                models_root=models_root,
                force=args.force,
                num_samples=args.num_samples,
                max_seq_length=args.max_seq_length,
                device_map=args.device_map,
                write_card=not args.no_card,
                dry_run=args.dry_run,
                cards_root=args.cards_dir,
            )
        except HyQuantError as exc:
            failures += 1
            print(f"error {exc}", file=sys.stderr)

    if failures:
        print(f"\n{failures} of {len(plans)} conversion(s) failed", file=sys.stderr)
        return 1
    return 0


def cmd_card(args: argparse.Namespace) -> int:
    recipes = _select_recipes(args)
    models_root = _models_root(args)
    pairs = [(recipe, scheme) for recipe in recipes for scheme in _select_schemes(recipe, args.scheme)]

    if args.output and len(pairs) > 1:
        raise HyQuantError("--output takes a single card; use --write to place each card in its output directory")

    for recipe, scheme in pairs:
        text = cards.render(recipe, scheme, models_root=models_root, cards_root=args.cards_dir)
        if args.output:
            destination = Path(args.output)
        elif args.write:
            destination = cards.card_destination(recipe, scheme, models_root)
        else:
            if len(pairs) > 1:
                print(f"<!-- {recipe.slug} · {scheme.name} -->")
            print(text)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")
        print(f"wrote {destination}")
    return 0


def cmd_upload(args: argparse.Namespace) -> int:
    recipes = _select_recipes(args)
    models_root = _models_root(args)
    plans = [(recipe, scheme) for recipe in recipes for scheme in _select_schemes(recipe, args.scheme)]

    if args.repo and len(plans) > 1:
        raise HyQuantError("--repo targets a single output; use --namespace to retarget several")

    failures = 0
    uploaded = 0
    namespace = args.namespace or os.environ.get("HF_NAMESPACE") or None
    for recipe, scheme in plans:
        output_dir = recipe.output_dir(scheme, models_root)
        if not quantize.looks_converted(output_dir):
            if args.all:
                print(f"skip  {output_dir.name}: not converted yet")
                continue
            failures += 1
            print(
                f"error {output_dir.name}: not converted yet; run "
                f"`hy-quant convert {recipe.slug} -s {scheme.name}` first",
                file=sys.stderr,
            )
            continue

        print(f"== {recipe.slug} · {scheme.name}")
        try:
            publish.publish(
                recipe,
                scheme,
                models_root=models_root,
                repo=args.repo,
                namespace=namespace,
                private=args.private,
                revision=args.revision,
                commit_message=args.commit_message,
                create_pr=args.create_pr,
                dry_run=args.dry_run,
                cards_root=args.cards_dir,
            )
            uploaded += 1
        except HyQuantError as exc:
            failures += 1
            print(f"error {exc}", file=sys.stderr)

    if failures:
        print(f"\n{failures} of {len(plans)} upload(s) failed", file=sys.stderr)
        return 1
    if not uploaded:
        print("nothing to upload", file=sys.stderr)
    return 0


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        env.load_dotenv(args.env_file)
        return args.handler(args)
    except HyQuantError as exc:
        print(f"hy-quant: error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("hy-quant: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
