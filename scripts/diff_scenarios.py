"""Show which config keys differ across two or more scenario directories.

Usage:
    uv run python scripts/diff_scenarios.py pooled/td3_hft_lob_state_space_pooled_streaming_selected_dsr \\
                                             pooled/ddpg_hft_lob_state_space_pooled_streaming_selected_dsr \\
                                             pooled/ppo_hft_lob_state_space_pooled_streaming_selected_dsr \\
                                             pooled/random_hft_lob_state_space_pooled_streaming_selected_dsr

    # Compare by short name (resolved under src/configs/scenarios/)
    uv run python scripts/diff_scenarios.py pooled/td3_h2_fees_1e4_dsr pooled/td3_h2_fees_1e5_dsr pooled/td3_h2_fees_1e6_dsr

    # Show ALL keys, not just differing ones
    uv run python scripts/diff_scenarios.py --all pooled/td3_... pooled/ddpg_...

    # Compare one YAML file only (default: every YAML file in the scenario)
    uv run python scripts/diff_scenarios.py --file evaluate.yaml pooled/td3_... pooled/ddpg_...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml
from rich.console import Console
from rich.table import Table

from cli.legacy import rename_options

_RENAMED = {"-f": "--file"}


_SCENARIOS_ROOT = Path("src/configs/scenarios")

# Keys whose values are long lists — show length instead of full value
_SUMMARISE_LISTS = {"data_paths", "val_data_paths"}

# Marks a key absent from a scenario. It must differ from None: an omitted key
# takes the dataclass default, while an explicit null overrides it (e.g.
# env.obs_clip: default 5.0, null = no clipping), so the two are different
# settings (#1975).
_MISSING: Any = object()


def _resolve(name: str) -> Path:
    p = Path(name)
    candidate = _SCENARIOS_ROOT / name
    # The scenario wins over a same-named directory in cwd; "./name" forces the
    # latter. A directory without YAML files would compare as an empty config.
    explicit = p.is_absolute() or name.startswith(".")
    for path in (p,) if explicit else (candidate, p):
        if any(path.glob("*.yaml")):
            return path
    raise SystemExit(f"Scenario not found: {name!r}  (tried {candidate} and {p})")


def _labels(dirs: list[Path]) -> list[str]:
    """Shortest trailing paths that tell the scenario directories apart."""
    parts = [d.resolve().parts for d in dirs]
    labels: list[str] = []
    for n in range(1, max(map(len, parts)) + 1):
        labels = ["/".join(p[-n:]) for p in parts]
        if len(set(labels)) == len(set(parts)):
            break
    return labels


def _load(scenario_dir: Path, filename: str) -> dict[str, Any]:
    yaml_path = scenario_dir / filename
    if not yaml_path.exists():
        return {}
    with yaml_path.open() as f:
        return yaml.safe_load(f) or {}


def load_scenario(scenario_dir: Path, filename: str | None) -> dict[str, Any]:
    """Flat config of one scenario.

    With no *filename* every component file (train/observation/evaluate...) is
    merged under a ``<file stem>.`` prefix: a scenario is the union of them, and
    arms that differ only in observation.yaml must not look identical.
    """
    if filename is not None:
        return _flatten(_load(scenario_dir, filename))
    flat: dict[str, Any] = {}
    for path in sorted(scenario_dir.glob("*.yaml")):
        # An empty file sets nothing, so it must not show up as a "{}" setting.
        if config := _load(scenario_dir, path.name):
            flat.update(_flatten(config, _key_part(path.stem)))
    return flat


def _key_part(key: Any) -> str:
    """Quote a key containing a dot or quote, so "a.b" differs from a: {b: ...}."""
    text = str(key)
    return repr(text) if any(c in text for c in ".'\"") else text


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Recursively flatten a nested dict to dotted keys."""
    out: dict[str, Any] = {}
    # An empty mapping is a leaf: recursing into it would drop the key.
    if isinstance(obj, dict) and (obj or not prefix):
        for k, v in obj.items():
            full_key = f"{prefix}.{_key_part(k)}" if prefix else _key_part(k)
            out.update(_flatten(v, full_key))
    elif isinstance(obj, list) and prefix.split(".")[-1] in _SUMMARISE_LISTS:
        # The hash keeps lists of equal length but different files distinct
        # in the comparison, which works on these display strings.
        digest = hashlib.sha1(  # noqa: S324 -- display fingerprint, not security
            json.dumps(obj, default=str).encode()
        ).hexdigest()[:8]
        out[prefix] = f"[{len(obj)} paths, sha1:{digest}]"
    else:
        out[prefix] = obj
    return out


def _str(v: Any) -> str:
    if v is _MISSING:
        return "[dim](unset)[/dim]"
    if v is None:
        return "null"
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        # The differing-keys filter compares these strings, so they must be
        # exact: `:g` kept 6 significant digits and hid real differences such
        # as 33333.333333333336 vs 33333.3 (#1791). repr is the shortest
        # round-trip form; ".0" is dropped so 0.0 still matches an int 0.
        text = repr(v)
        return text[:-2] if text.endswith(".0") else text
    return str(v)


def _typed(v: Any) -> str:
    """Comparison form: `_str` with strings quoted, so "true" differs from true."""
    return repr(v) if isinstance(v, str) else _str(v)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Show config differences across scenario directories.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("scenarios", nargs="+", help="Scenario names or paths")
    parser.add_argument(
        "--all",
        "-a",
        action="store_true",
        help="Show all keys, not just differing ones",
    )
    parser.add_argument(
        "--file",
        default=None,
        help="Compare only this YAML file within each scenario dir "
        "(default: all of them, keys prefixed by file name)",
    )
    args = parser.parse_args(rename_options(sys.argv[1:], _RENAMED))

    console = Console()

    if len(args.scenarios) < 2:
        console.print("[red]Need at least 2 scenarios to compare.[/red]")
        sys.exit(1)

    dirs = [_resolve(s) for s in args.scenarios]
    labels = _labels(dirs)

    # A missing file loads as {}, so a mistyped --file (or "train" without
    # ".yaml") would otherwise certify every scenario as identical (#1710).
    if args.file is not None:
        missing = [
            label
            for d, label in zip(dirs, labels, strict=True)
            if not (d / args.file).is_file()
        ]
        if len(missing) == len(dirs):
            console.print(f"[red]{args.file!r} not found in any scenario.[/red]")
            sys.exit(1)
        if missing:
            console.print(
                f"[yellow]{args.file!r} missing from: {', '.join(missing)}[/yellow]"
            )

    configs = [load_scenario(d, args.file) for d in dirs]

    all_keys = sorted({k for cfg in configs for k in cfg})

    # Filter to only differing keys unless --all
    if not args.all:
        all_keys = [
            k
            for k in all_keys
            if len({_typed(cfg.get(k, _MISSING)) for cfg in configs}) > 1
        ]

    if not all_keys:
        console.print("[green]All configs are identical.[/green]")
        return

    t = Table(show_header=True, header_style="bold", show_lines=False)
    t.add_column("Key", style="cyan", no_wrap=True)
    for label in labels:
        # fold: an ellipsis could cut two headers down to the same text.
        t.add_column(label, justify="left", overflow="fold")

    for key in all_keys:
        values = [_str(cfg.get(key, _MISSING)) for cfg in configs]
        typed = [_typed(cfg.get(key, _MISSING)) for cfg in configs]
        # Show the quotes when values of different types would print the same.
        if len(set(values)) < len(set(typed)):
            values = typed
        # Highlight cells that differ from the first column
        styled = []
        for i, v in enumerate(values):
            if i == 0 or v == values[0]:
                styled.append(v)
            else:
                styled.append(f"[yellow]{v}[/yellow]")
        t.add_row(key, *styled)

    scope = args.file or "all files"
    title = f"Differing keys ({scope})" if not args.all else f"All keys ({scope})"
    console.print()
    console.print(f"[bold]{title}[/bold]  [dim]({len(all_keys)} keys shown)[/dim]")
    console.print(t)
    console.print()
    console.print("[dim]Yellow = differs from first scenario.[/dim]")


if __name__ == "__main__":
    main()
