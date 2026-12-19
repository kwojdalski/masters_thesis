"""Accept the command-line names used before the December 2026 renaming.

Old spellings are translated to the current ones before parsing, with a warning on
stderr. Every rename is data, so dropping support means deleting table entries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import takewhile
from typing import Final, NoReturn

import click
from typer.core import TyperCommand, TyperGroup

# The value is now the command's positional argument.
POSITIONAL: Final = "an argument"

# An option maps to its new name, to POSITIONAL, or to the tokens replacing a flag.
Renames = Mapping[str, str | tuple[str, ...]]

SCENARIO: Final[Renames] = {
    "--scenario": POSITIONAL,
    "--config": POSITIONAL,
    "-c": POSITIONAL,
}
# -o means --output elsewhere, so it is retired here before it can change meaning.
OVERRIDE: Final[Renames] = {"-o": "--config-override"}


def warn_deprecated(old: str, new: str) -> None:
    """Tell the user which name replaced the one they typed."""
    click.secho(f"Warning: {old} is deprecated, use {new}.", fg="yellow", err=True)


def _usage_error(message: str) -> NoReturn:
    # Not click.UsageError: argparse scripts call rename_options too and would
    # show it as a traceback.
    click.secho(f"Error: {message}", fg="red", err=True)
    raise SystemExit(2)


def rename_options(
    args: Sequence[str], renames: Renames, *, warn: bool = True
) -> list[str]:
    """Return *args* with every old option replaced by its current spelling."""
    positional: list[str] = []
    rest: list[str] = []
    queue = iter(args)
    for token in queue:
        if token == "--":  # noqa: S105 -- end of options, not a password
            rest += [token, *queue]
            break
        name, has_value, value = token.partition("=")
        if not token.startswith("--"):
            name, has_value, value = token, "", ""
            # "-cNAME". Not -v, which may start a cluster of flags.
            if token[:2] in renames and token[:2] != "-v" and len(token) > 2:
                name, has_value, value = token[:2], "=", token[2:]
        new = renames.get(name)
        if new is None:
            rest.append(token)
            continue
        if warn:
            shown = new if isinstance(new, str) else " ".join(new)
            warn_deprecated(name, shown or "the command without it")
        if new is POSITIONAL:
            if not has_value:
                value = next(queue, "")
                # Completion (warn=False) parses unfinished lines; never exit there.
                if warn and (not value or (value[0] == "-" and value != "-")):
                    _usage_error(f"Option '{name}' requires an argument.")
            # In front, where no option taking several values can swallow it.
            positional.append(value)
        elif isinstance(new, tuple):
            if has_value and warn:
                _usage_error(f"Option '{name}' does not take a value.")
            rest += new
        else:
            rest.append(f"{new}={value}" if has_value else new)
    return [*positional, *rest]


def renamed(*tables: Renames, base: type[click.Command] = TyperCommand) -> type:
    """Command class that also accepts the old option names in *tables*."""
    renames = {old: new for table in tables for old, new in table.items()}

    class _Renamed(base):
        def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
            warn = not ctx.resilient_parsing
            return super().parse_args(ctx, rename_options(args, renames, warn=warn))

    return _Renamed


_COMMANDS: Final[dict[tuple[str, ...], tuple[str, ...]]] = {
    ("ps",): ("run", "list"),
    ("attach",): ("run", "status"),
    ("prepare-data",): ("data", "prepare"),
    ("collect-results",): ("result", "collect"),
    ("feature-research",): ("feature", "select"),
    ("validate", "config"): ("config", "check"),
    ("validate", "data"): ("data", "check"),
    ("validate", "guardrails"): ("guardrail", "check"),
    ("peek", "dataset"): ("data", "preview"),
    ("peek", "configs"): ("config", "list"),
}
# One command listed and deleted, depending on its options.
_COLLECTIONS: Final = {
    "checkpoints": "checkpoint",
    "experiments": "experiment",
    "scenarios": "scenario",
    "artifacts": "artifact",
}


def _has(args: Sequence[str], *options: str) -> bool:
    # A standalone "--" ends the options; what follows is positional.
    before_end = takewhile(lambda t: t != "--", args)
    return any(token.partition("=")[0] in options for token in before_end)


def rename_command(args: Sequence[str], *, warn: bool = True) -> list[str]:
    """Return *args* with an old command replaced by its current path."""
    start = 0
    while start < len(args) and args[start].startswith("-"):
        start += 2 if args[start] == "--log-regex" else 1
    before, words = list(args[:start]), list(args[start:])
    if not words:
        return list(args)

    new: tuple[str, ...] | None = None
    length = 1
    if words[0] in _COLLECTIONS:
        verb = "list"
        if _has(words, "--purge"):
            verb = "prune"
        elif _has(words, "--delete", "--delete-all"):
            verb = "remove"
        new = (_COLLECTIONS[words[0]], verb)
    elif words[:2] == ["data", "generate"]:
        length = 2
        if _has(words, "--list"):
            new = ("data", "list")
        elif _has(words, "--copy"):
            new = ("data", "copy")
    else:
        for length in (2, 1):
            new = _COMMANDS.get(tuple(words[:length]))
            if new:
                break
    if new is None:
        return list(args)
    if warn:
        warn_deprecated(f"`{' '.join(words[:length])}`", f"`{' '.join(new)}`")
    return [*before, *new, *words[length:]]


class RenamedGroup(TyperGroup):
    """Root command that also accepts the old command names."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        """Translate an old command before Click looks it up."""
        warn = not ctx.resilient_parsing
        return super().parse_args(ctx, rename_command(args, warn=warn))
