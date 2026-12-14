"""Sinapsis CLI-compatible Rich presentation, independent of command parsing."""

import argparse
import sys
from dataclasses import dataclass
from typing import Any, TextIO

from rich.console import Console
from rich.table import Table
from rich.text import Text


@dataclass(frozen=True, slots=True)
class CLITheme:
    """Match the profile-aware Sinapsis CLI's Typer help palette."""

    banner: str = "⚡ SINAPSIS CLI "
    banner_style: str = "bold #00F5FF on #1E1B4B"
    heading_style: str = "bold #FF79C6"
    option_style: str = "bold #00F5FF"


THEME = CLITheme()


class BrandedParser(argparse.ArgumentParser):
    """Keep existing parser behavior, applying the same branding as Typer help."""

    def print_help(self, file: TextIO | None = None) -> None:
        """Render help without visible panel borders, or ANSI in redirected output."""
        console = Console(file=file or sys.stdout, highlight=False)
        console.print(Text(THEME.banner, style=THEME.banner_style))
        console.print(Text("Infrastructure · Local runtimes", style=THEME.heading_style))
        console.print()
        for line in self.format_help().splitlines():
            if line and not line.startswith(" ") and line.endswith(":"):
                console.print(Text(line, style=THEME.heading_style))
            else:
                console.print(Text(line), soft_wrap=True)


def render_runtimes(result: dict[str, Any]) -> None:
    """Present runtime aliases and real Docker identities without exposing secrets."""
    console = Console(highlight=False)
    console.print(Text(THEME.banner, style=THEME.banner_style))
    console.print(Text("Managed local runtimes", style=THEME.heading_style))
    if not result["runtimes"]:
        console.print("No ready managed runtimes.")
        return
    table = Table(box=None, header_style=THEME.heading_style, show_lines=False)
    for heading in ("Runtime", "Variant", "Backend", "Status", "API URL", "Containers"):
        table.add_column(heading, overflow="fold")
    for entry in result["runtimes"]:
        containers = "\n".join(f"{item['name']} ({item['id'][:12]})" for item in entry["containers"])
        table.add_row(
            Text(entry["runtime"], style=THEME.option_style),
            Text(entry["variant"] or "—"),
            Text(entry["backend"]),
            Text(entry["status"]),
            Text(entry["api_url"]),
            Text(containers or "—"),
        )
    console.print(table)
