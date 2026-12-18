"""Dispatcher for the optional render-assets pack (`./city render-assets <kind>`).

Each kind builds one family of binary assets into CITY_CACHE (docs: ARCH1 section 3.3 and 3.8).
`materials` lives in `material_pack`. The other kinds belong to later beads. They run as their
own program, and this module reports a missing program plainly so neither side waits for the other.
"""
import os
from pathlib import Path
import subprocess
import sys

from .context import DEFAULT_CACHE, ROOT

# kind -> (owning bead, program, how to run it)
EXTERNAL = {
    "crowns": ("P2-06 vilnius-yxl.16", "harness/tree_crowns.py", "python"),
    "trees": ("P4-03 vilnius-yxl.30", "harness/trees/bake-trees.mjs", "node"),
    "roofs": ("P4-07 vilnius-yxl.34", "harness/roofs_3d.py", "python"),
    "skyvis": ("P4-09 vilnius-yxl.36", "harness/sky_visibility.py", "python"),
}
KINDS = ("materials",) + tuple(EXTERNAL)


def add_parser(commands):
    parser = commands.add_parser(
        "render-assets",
        help="Build one family of render-assets binaries into CITY_CACHE (materials, crowns, trees, roofs, skyvis).")
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("--cache", default=os.environ.get("CITY_CACHE", DEFAULT_CACHE))
    parser.add_argument("--offline", action="store_true", help="Use only files already in the cache.")
    parser.add_argument("--force", action="store_true", help="Re-encode even when the receipts match.")
    parser.add_argument("--lock", action="store_true",
                        help="materials only: download the sources and write their SHA-256 into the manifest.")
    parser.add_argument("passthrough", nargs="*", help="Extra arguments handed to a kind that runs as its own program.")
    return parser


def run_external(kind, args, root=ROOT):
    bead, program, runner = EXTERNAL[kind]
    path = Path(root) / program
    if not path.is_file():
        print(f"render-assets {kind}: not built yet. {program} arrives with {bead}.", file=sys.stderr)
        return 2
    command = [sys.executable, "-m", "harness." + path.stem] if runner == "python" else ["node", str(path)]
    command += ["--cache", str(args.cache)] if runner == "python" else []
    command += ["--offline"] if args.offline else []
    return subprocess.call(command + list(args.passthrough), cwd=root)


def command(args):
    """Run the chosen kind and return a process exit status (0 on success)."""
    if args.kind == "materials":
        from .material_pack import command as materials_command
        return materials_command(args)
    return run_external(args.kind, args)
