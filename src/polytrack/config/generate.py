"""
generate.py
===========
Renders schema.SCHEMA into human-facing documents: a YAML template
(`--emit-template`, for comparing against config/default.yaml - see that
module's own docstring for why default.yaml stays hand-maintained rather
than being overwritten by this output) and a Markdown reference
(`--emit-docs`, the source of docs/configuration.md - see README.md's
Configuration section).

    python -m polytrack.config.generate --emit-template > /tmp/check.yaml
    python -m polytrack.config.generate --emit-docs > docs/configuration.md
"""

from __future__ import annotations

import argparse
import sys

from polytrack.config.schema import SCHEMA, sections, fields_in, Field


def _type_name(f: Field) -> str:
    """Display name for f.type, whether it's declared as a single type or
    a union of types (e.g. downscale_factor's `(int, str)` - a manual
    factor OR the literal string "auto"; see docs/low-res-fgbg-plan.md
    §5.1). Mirrors polytrack.config.loader's own _type_name."""
    types = f.type if isinstance(f.type, tuple) else (f.type,)
    return " or ".join(t.__name__ for t in types)


def _yaml_scalar(value) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return f'"{value}"' if value else '""'
    if value is None:
        return "null"
    return str(value)


def emit_template() -> str:
    """A flat, comment-annotated rendering of every non-optional field at
    its default, and every optional field commented out - the same
    convention config/default.yaml already uses by hand for kalman_* etc.
    Grouped by section/group in schema declaration order. Not YAML-nested
    rendering (ruamel round-tripping every dict/list shape reliably while
    keeping comments aligned is real effort for marginal gain over this) -
    it's meant for eyeballing/diffing against default.yaml, not for
    replacing it as a config main.py loads directly."""
    lines: list[str] = []
    for section in sections():
        lines.append(f"# {'=' * 74}")
        lines.append(f"# {section}")
        lines.append(f"# {'=' * 74}")
        last_group = None
        for f in [x for x in SCHEMA if x.section == section]:
            if f.group != last_group:
                lines.append(f"# --- {f.group} ---" if f.group else "")
                last_group = f.group
            prefix = "# " if f.optional else ""
            marker = "" if f.tier == "tuning" else f" [{f.tier}]"
            lines.append(f"{prefix}{f.dotted}: {_yaml_scalar(f.default)}{marker}  # {f.help}")
        lines.append("")
    return "\n".join(lines)


def emit_docs() -> str:
    """Markdown reference grouped by section/group, in schema order. This
    is what backs docs/configuration.md - see README.md's Configuration
    section, which links there instead of duplicating field descriptions
    that would go stale."""
    lines = ["# Polytrack configuration reference", "",
             "Generated from `src/polytrack/config/schema.py` - do not hand-edit; "
             "regenerate with `python -m polytrack.config.generate --emit-docs`.",
             "",
             "Every key below can be set in a Polytrack YAML config (see "
             "`config/default.yaml` for an annotated starting point, or "
             "`config/example.yaml` for a complete real-world configuration). "
             "Fields marked *optional* may be omitted entirely - the code falls "
             "back to a documented default.", "",
             "Every field carries a tier (see `docs/config-ux-plan.md`), which is "
             "also what the desktop Setup screen uses to decide how prominently to "
             "show it:", "",
             "- **essential** - a run cannot produce correct results until this is "
             "set. Always shown.",
             "- **tuning** - has a sensible default, but is what you legitimately "
             "change after looking at your first run's output.",
             "- **expert** - algorithm internals with tuned defaults; changing one "
             "without ground truth to measure against usually makes things worse.",
             ""]
    for section in sections():
        lines.append(f"## {section}")
        last_group = None
        for f in [x for x in SCHEMA if x.section == section]:
            if f.group != last_group:
                if f.group:
                    lines.append("")
                    lines.append(f"### {f.group}")
                    lines.append("")
                last_group = f.group
            tags = [f.tier]
            if f.optional:
                tags.append("optional")
            tag_str = f" _({', '.join(tags)})_"
            lines.append(f"- **`{f.dotted}`**{tag_str} — {f.help}")
            detail = [f"type: `{_type_name(f)}`", f"default: `{f.default!r}`"]
            if f.value_range:
                detail.append(f"range: {f.value_range}")
            if f.choices:
                detail.append(f"choices: {list(f.choices)}")
            lines.append(f"  ({'; '.join(detail)})")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emit-template", action="store_true")
    ap.add_argument("--emit-docs", action="store_true")
    args = ap.parse_args()
    if args.emit_template:
        sys.stdout.write(emit_template())
    elif args.emit_docs:
        sys.stdout.write(emit_docs())
    else:
        ap.error("pass --emit-template or --emit-docs")


if __name__ == "__main__":
    main()
