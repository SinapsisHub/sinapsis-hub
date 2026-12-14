"""Generate the public discovery catalog in a Sinapsis Hub checkout."""

import argparse
import json
from pathlib import Path

from sinapsis_infra.projects.discovery import CATALOG, generate_catalog


def main() -> None:
    """Write the generated catalog at the selected hub root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    content = generate_catalog(args.root)
    (args.root / CATALOG).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
