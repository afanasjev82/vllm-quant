"""``vllm-quant`` command line interface.

    vllm-quant list                              # catalog x scheme matrix and status
    vllm-quant schemes                           # quantization schemes and hardware needs
    vllm-quant convert hy-mt3-30b-a3b            # every scheme declared by that model
    vllm-quant convert hy-mt3-30b-a3b -s nvfp4   # one scheme
    vllm-quant convert --all --dry-run           # preview everything
    vllm-quant upload hy-mt3-30b-a3b -s nvfp4    # push a converted checkpoint to the Hub
    vllm-quant card hy-mt3-30b-a3b -s nvfp4      # print a model card without converting
    vllm-quant calibration hy-mt3-7b             # describe the calibration set (no GPU)
    vllm-quant new my-model --model-id org/repo  # scaffold a catalog entry
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import __version__, cards, env, paths, publish, quantize
from .errors import VllmQuantError
from .recipes import RECIPE_FILENAME, Recipe, find_recipe, load_recipes, load_recipe
from .report import Reporter, format_bytes
from .schemes import SCHEMES, Scheme, resolve_scheme

EPILOG = """\
examples:
  vllm-quant list
  vllm-quant convert hy-mt3-7b --scheme w4a16
  vllm-quant convert hy-mt3-30b-a3b --scheme w4a16 nvfp4
  vllm-quant convert --all --dry-run
  vllm-quant convert hy-mt3-7b --force
  vllm-quant calibration hy-mt3-7b
  vllm-quant upload hy-mt3-30b-a3b --scheme nvfp4 --dry-run
  vllm-quant upload --all --private
  vllm-quant card hy-mt3-30b-a3b --scheme nvfp4 --write
  vllm-quant new my-model --model-id acme/My-Model --schemes w4a16 nvfp4

the catalog (one directory per base model) is committed; converted checkpoints
land in models/ and are git-ignored. HF_TOKEN is read from the environment or
from .env (see .env.example).
"""


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def _color_flag() -> argparse.ArgumentParser:
    """`--no-color` after the command, for commands that do not take the common options."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--no-color", action="store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    return parser


def _common(model_arg: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(model_arg, nargs="*", metavar="MODEL", help="catalog slug(s) or paths to a recipe.toml")
    parser.add_argument("--all", action="store_true", help="every model in the catalog")
    parser.add_argument("-s", "--scheme", nargs="+", metavar="SCHEME", help="scheme(s); default: all in the recipe")
    parser.add_argument(
        "--no-color",
        action="store_true",
        default=argparse.SUPPRESS,
        help="disable ANSI colours (also accepted before the command)",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vllm-quant",
        description=(
            "Recipe-driven llm-compressor wrapper: quantize a model to W4A16/NVFP4 "
            "compressed-tensors for vLLM, and publish it to the Hugging Face Hub."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    overrides = parser.add_argument_group("directory overrides")
    overrides.add_argument("--catalog-dir", type=Path, help="where <slug>/recipe.toml entries live (default: catalog/)")
    overrides.add_argument("--models-dir", type=Path, help="where converted checkpoints go (default: models/)")
    overrides.add_argument(
        "--env-file",
        type=Path,
        help="environment file to load first (default: .env; use /dev/null to disable)",
    )
    overrides.add_argument("--no-color", action="store_true", help="disable ANSI colours (also honours NO_COLOR)")

    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    list_parser = subparsers.add_parser(
        "list", parents=[_color_flag()], help="show the catalog, its schemes and conversion status"
    )
    list_parser.set_defaults(handler=cmd_list)

    schemes_parser = subparsers.add_parser(
        "schemes", parents=[_color_flag()], help="show quantization schemes and hardware requirements"
    )
    schemes_parser.set_defaults(handler=cmd_schemes)

    convert_parser = subparsers.add_parser(
        "convert",
        parents=[_common("models")],
        help="quantize one or more models",
        description="Quantize one or more models. Existing outputs are skipped unless --force is given.",
    )
    convert_parser.add_argument("--force", action="store_true", help="re-quantize even if weights already exist")
    convert_parser.add_argument("--dry-run", action="store_true", help="print the plan without loading anything")
    convert_parser.add_argument(
        "--num-samples", type=int, help="override the calibration row count (the output then shows as stale)"
    )
    convert_parser.add_argument(
        "--max-seq-length", type=int, help="override the calibration sequence length (same caveat)"
    )
    convert_parser.add_argument(
        "--device-map", choices=("none", "cuda", "cpu", "auto", "auto_offload"), help="override device_map"
    )
    convert_parser.add_argument("--no-card", action="store_true", help="skip writing README.md into the output")
    convert_parser.add_argument(
        "--verbose", action="store_true", help="show llm-compressor's own log on the console (also saved to the output)"
    )
    convert_parser.set_defaults(handler=cmd_convert)

    upload_parser = subparsers.add_parser(
        "upload",
        aliases=["publish"],
        parents=[_common("models")],
        help="upload converted checkpoints to the Hugging Face Hub",
        description=(
            "Upload converted checkpoints to the Hugging Face Hub. The repository comes from the "
            "recipe's [cards.<scheme>] section unless --repo/--namespace overrides it. Repositories "
            "already matching the local output are skipped unless --force is given. The token is "
            "read from $HF_TOKEN, $HUGGING_FACE_HUB_TOKEN, .env, or a previous `hf login`."
        ),
    )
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
    upload_parser.add_argument("--force", action="store_true", help="upload even if the repository already matches")
    upload_parser.add_argument("--dry-run", action="store_true", help="show what would be uploaded, upload nothing")
    upload_parser.set_defaults(handler=cmd_upload)

    card_parser = subparsers.add_parser(
        "card", parents=[_common("models")], help="render a model card without converting"
    )
    card_parser.add_argument("--write", action="store_true", help="write into the output directory")
    card_parser.add_argument("-o", "--output", type=Path, help="write to this exact path (implies --write)")
    card_parser.set_defaults(handler=cmd_card)

    calibration_parser = subparsers.add_parser(
        "calibration",
        parents=[_color_flag()],
        help="build and describe a model's calibration set (tokenizer only, no GPU)",
        description=(
            "Build the exact calibration set a conversion would use and describe it: rows, tokens, "
            "sequences, rows per language direction and a few rendered rows. Loads the tokenizer and "
            "the calibration dataset, never the model weights."
        ),
    )
    calibration_parser.add_argument("model", metavar="MODEL", help="catalog slug or path to a recipe.toml")
    calibration_parser.add_argument(
        "--show", type=int, default=3, metavar="N", help="rendered rows to print (default: 3)"
    )
    calibration_parser.set_defaults(handler=cmd_calibration)

    new_parser = subparsers.add_parser(
        "new",
        help="scaffold a catalog entry (recipe.toml + card templates)",
        description="Create catalog/<slug>/recipe.toml and one card template per scheme.",
    )
    new_parser.add_argument("slug", help="catalog directory name, e.g. hy-mt3-1.8b")
    new_parser.add_argument("--model-id", required=True, help="Hub model id, e.g. tencent/Hy-MT3-1.8B")
    new_parser.add_argument("--name", help="output/model name (default: derived from --model-id)")
    new_parser.add_argument("--schemes", nargs="+", default=["w4a16"], help="schemes to support (default: w4a16)")
    new_parser.add_argument("--family", help="model family, used in served-model-name (default: slug prefix)")
    new_parser.add_argument("--architecture", default="unknown")
    new_parser.add_argument("--params", default="")
    new_parser.add_argument("--active-params", default="")
    new_parser.add_argument("--namespace", default="afanasjev", help="Hub namespace for the card repos")
    new_parser.add_argument("--force", action="store_true", help="overwrite an existing entry")
    new_parser.set_defaults(handler=cmd_new)

    return parser


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _reporter(args: argparse.Namespace) -> Reporter:
    color = False if getattr(args, "no_color", False) else None
    return Reporter(color=color)


def _models_root(args: argparse.Namespace) -> Path:
    return (args.models_dir or paths.default_models_dir()).resolve()


def _select_models(args: argparse.Namespace) -> list[Recipe]:
    if args.all and args.models:
        raise VllmQuantError("pass either model names or --all, not both")
    if args.all:
        return load_recipes(args.catalog_dir)
    if not args.models:
        raise VllmQuantError("no model given; pass a catalog slug, a recipe.toml path, or --all")
    return [find_recipe(name, args.catalog_dir) for name in args.models]


def _select_schemes(recipe: Recipe, requested: list[str] | None) -> list[Scheme]:
    if not requested:
        return list(recipe.schemes)
    schemes = [resolve_scheme(name) for name in requested]
    missing = [scheme.name for scheme in schemes if scheme not in recipe.schemes]
    if missing:
        declared = ", ".join(scheme.name for scheme in recipe.schemes)
        raise VllmQuantError(
            f"{recipe.slug} does not declare scheme(s) {missing}; it supports: {declared}. "
            f"Add the scheme to 'schemes = [...]' (and a [cards.<scheme>] section with a template) to enable it."
        )
    return schemes


def _pairs(args: argparse.Namespace) -> list[tuple[Recipe, Scheme]]:
    return [(recipe, scheme) for recipe in _select_models(args) for scheme in _select_schemes(recipe, args.scheme)]


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_list(args: argparse.Namespace) -> int:
    reporter = _reporter(args)
    models_root = _models_root(args)
    rows = []
    converted = stale = 0
    for recipe in load_recipes(args.catalog_dir):
        for scheme in recipe.schemes:
            output = recipe.output_dir(scheme, models_root)
            if not quantize.looks_converted(output):
                status, size = "missing", "-"
            else:
                files, total = quantize.inventory(output)
                size = format_bytes(total)
                if quantize.calibration_is_current(recipe, output):
                    converted += 1
                    status = "converted"
                else:
                    stale += 1
                    status = "stale"
            rows.append([recipe.slug, scheme.name, recipe.model.id, status, size])

    reporter.rule("catalog")
    reporter.table(["MODEL", "SCHEME", "BASE MODEL", "STATUS", "SIZE"], rows)
    reporter.line()
    reporter.line(f"  {converted}/{len(rows)} outputs converted · {models_root}")
    if stale:
        reporter.line(f"  {stale} stale: calibrated with a different recipe than the catalog has now; convert --force")
    return 0


def cmd_schemes(args: argparse.Namespace) -> int:
    reporter = _reporter(args)
    rows = [
        [scheme.name, ", ".join(scheme.aliases) or "-", scheme.title, "Blackwell" if scheme.requires_blackwell else "any"]
        for scheme in SCHEMES
    ]
    reporter.rule("schemes")
    reporter.table(["SCHEME", "ALIASES", "DESCRIPTION", "GPU"], rows)
    reporter.line()
    for scheme in SCHEMES:
        reporter.line(f"  {reporter.paint(scheme.name, '\033[1m')}  ->  {scheme.suffix}")
        reporter.line(f"    {scheme.summary}")
    return 0


def cmd_calibration(args: argparse.Namespace) -> int:
    reporter = _reporter(args)
    recipe = find_recipe(args.model, args.catalog_dir)
    spec = recipe.calibration
    data = quantize.build_calibration(recipe)
    packing = f" packed, up to {spec.max_seq_length} tokens each" if data.packed else ""

    reporter.rule(f"calibration · {recipe.slug}")
    rows = [
        ("source", spec.source),
        ("rows", f"{data.rows} ({len(set(data.texts))} distinct)"),
        ("tokens", f"{data.tokens}  (~{data.tokens / data.rows:.1f} per row)"),
        ("sequences", f"{data.sequences}{packing}"),
    ]
    if data.directions:
        counts = sorted(set(data.directions.values()))
        spread = str(counts[0]) if len(counts) == 1 else f"{counts[0]}-{counts[-1]}"
        rows.append(("directions", f"{len(data.directions)} · {spread} rows each"))
        rows.append(("rows hold", "prompt + reference translation" if spec.include_reference else "prompt only"))
    if data.truncated:
        rows.append(("truncated", f"{data.truncated} rows longer than max_seq_length {spec.max_seq_length}, cut short"))
    rows.append(("sha256", data.sha256))
    reporter.kv(rows)
    for text in data.texts[: max(args.show, 0)]:
        reporter.line()
        reporter.line(f"  {text!r}")
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    reporter = _reporter(args)
    models_root = _models_root(args)
    pairs = _pairs(args)

    failures = 0
    for recipe, scheme in pairs:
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
                verbose=args.verbose,
                reporter=reporter,
            )
        except VllmQuantError as exc:
            failures += 1
            reporter.line()
            reporter.step("error", str(exc), tag_color="\033[31m")
        reporter.line()

    if failures:
        print(f"{failures} of {len(pairs)} conversion(s) failed", file=sys.stderr)
        return 1
    return 0


def cmd_upload(args: argparse.Namespace) -> int:
    reporter = _reporter(args)
    models_root = _models_root(args)
    pairs = _pairs(args)
    namespace = args.namespace or os.environ.get("HF_NAMESPACE") or None

    if args.repo and len(pairs) > 1:
        raise VllmQuantError("--repo targets a single output; use --namespace to retarget several")

    failures = 0
    for recipe, scheme in pairs:
        output_dir = recipe.output_dir(scheme, models_root)
        if not quantize.looks_converted(output_dir):
            if args.all:
                reporter.step("skip", f"{output_dir.name}: not converted yet", "", "\033[33m")
                continue
            failures += 1
            reporter.step("error", f"{output_dir.name}: not converted yet", tag_color="\033[31m")
            reporter.step("hint", f"vllm-quant convert {recipe.slug} -s {scheme.name}", tag_color="\033[36m")
            continue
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
                force=args.force,
                dry_run=args.dry_run,
                reporter=reporter,
            )
        except VllmQuantError as exc:
            failures += 1
            reporter.line()
            reporter.step("error", str(exc), tag_color="\033[31m")
        reporter.line()

    if failures:
        print(f"{failures} of {len(pairs)} upload(s) failed", file=sys.stderr)
        return 1
    return 0


def cmd_card(args: argparse.Namespace) -> int:
    models_root = _models_root(args)
    pairs = _pairs(args)
    if args.output and len(pairs) > 1:
        raise VllmQuantError("--output takes a single card; use --write to place each card in its output directory")

    skipped = 0
    for recipe, scheme in pairs:
        text = cards.render(recipe, scheme, models_root=models_root)
        if args.output:
            destination = Path(args.output)
        elif args.write:
            destination = cards.card_destination(recipe, scheme, models_root)
            if not quantize.looks_converted(destination.parent):
                # Do not create output directories, or cards without weights, for models never converted.
                print(f"skip {destination.parent.name}: not converted yet")
                skipped += 1
                continue
            if not quantize.calibration_is_current(recipe, destination.parent):
                # The card would describe a calibration these weights never had.
                print(f"skip {destination.parent.name}: stale weights (convert --force first)")
                skipped += 1
                continue
        else:
            if len(pairs) > 1:
                print(f"<!-- {recipe.slug} · {scheme.name} -->")
            print(text)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")
        print(f"wrote {destination}")
    return 1 if skipped and skipped == len(pairs) else 0


CARD_STUB = """---
base_model: ${model.id}
base_model_relation: quantized
license: ${model.license}
pipeline_tag: text-generation
library_name: transformers
quantized_by: ${card.author}
tags:
${card.tags}
---

# ${output.name}

TODO: one sentence on what the base model is and what this quantization buys.

## Quantization Details
* **Base Model:** `${model.id}` (${model.size} parameters, `${model.architecture}` architecture)
* **Method:** ${scheme.title} via `llmcompressor`
* **Ignored Layers:** ${quant.ignore} kept in original precision
* **Calibration Dataset:** ${calibration.num_samples} samples from `${calibration.source}` (`max_seq_length=${calibration.max_seq_length}`)

## Deployment with vLLM

TODO: paste the vllm serve command that fits this model on the target GPU, and
delete this line. Keep it inside one fenced bash block.

```bash
vllm serve ${card.repo} \\
  --tensor-parallel-size=1 \\
  --served-model-name=${model.family} \\
  --trust-remote-code
```

## Reproduce

```bash
${command}
```

## License
Inherits the **${model.license}** license from [${model.id}](https://huggingface.co/${model.id}).
"""


def cmd_new(args: argparse.Namespace) -> int:
    reporter = _reporter(args)
    catalog = (args.catalog_dir or paths.catalog_dir()).resolve()
    entry = catalog / args.slug
    if entry.exists() and not args.force:
        raise VllmQuantError(f"{entry} already exists; pass --force to overwrite")

    schemes = [resolve_scheme(name) for name in args.schemes]
    model_name = args.name or args.model_id.split("/")[-1]
    family = args.family or args.slug.split("-")[0]

    lines = [
        "# Scaffolded by `vllm-quant new`. Fill in TODO values before converting.",
        f'schemes = [{", ".join(f'"{scheme.name}"' for scheme in schemes)}]',
        "",
        "[model]",
        f'id = "{args.model_id}"',
        f'name = "{model_name}"',
        f'family = "{family}"',
        f'architecture = "{args.architecture}"',
        f'params = "{args.params}"',
    ]
    if args.active_params:
        lines.append(f'active_params = "{args.active_params}"')
    lines += [
        'license = "apache-2.0"',
        "trust_remote_code = true",
        "# TODO: set true for MoE models whose experts are fused 3-D parameters (e.g. hy_v3)",
        "load_context = false",
        'device_map = "cuda"',
        "",
        "[calibration]",
        'dataset = "HuggingFaceH4/ultrachat_200k"',
        'split = "train_sft"',
        "num_samples = 256",
        "max_seq_length = 2048",
        "",
        "[quant]",
        'ignore = ["lm_head"]',
        "",
    ]
    for scheme in schemes:
        repo_name = f"{args.namespace}/{model_name}{scheme.suffix}"
        tags = [args.slug.split("-")[0], scheme.name, "compressed-tensors", "vllm"]
        lines += [
            f"[cards.{scheme.name}]",
            f'repo = "{repo_name}"',
            "tags = [" + ", ".join(f'"{tag}"' for tag in tags) + "]",
            "",
        ]

    entry.mkdir(parents=True, exist_ok=True)
    (entry / RECIPE_FILENAME).write_text("\n".join(lines), encoding="utf-8")
    for scheme in schemes:
        (entry / f"{scheme.name}.md").write_text(CARD_STUB, encoding="utf-8")

    reporter.rule(f"new catalog entry · {args.slug}")
    reporter.kv(
        [
            ("recipe", str(entry / RECIPE_FILENAME)),
            ("cards", ", ".join(f"{scheme.name}.md" for scheme in schemes)),
        ]
    )
    reporter.line()
    reporter.step("next", "fill in the TODOs, then:", tag_color="\033[36m")
    reporter.step("", f"vllm-quant convert {args.slug} --dry-run", "")
    reporter.step("", f"vllm-quant card {args.slug} -s {schemes[0].name}", "")
    return 0


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.no_color:
        os.environ["NO_COLOR"] = "1"
    try:
        env.load_dotenv(args.env_file)
        return args.handler(args)
    except VllmQuantError as exc:
        print(f"vllm-quant: error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("vllm-quant: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
