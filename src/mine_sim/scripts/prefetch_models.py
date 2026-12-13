#!/usr/bin/env python3
"""Prefetch Gazebo Fuel models referenced by a world SDF (including nested includes).

Runs before launching Gazebo so `spawner` never hits its 60 s controller-manager timeout
while Fuel models are being downloaded on the first run.

usage: prefetch_models.py <world.sdf>
"""
from collections import deque
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import unquote, urlparse

FUEL_ROOT = Path.home() / ".gz" / "fuel"
URI_RE = re.compile(r"<uri>\s*(https?://[^<\s]+)\s*</uri>")


def find_gz_bin() -> str:
    gz = shutil.which("gz")
    if gz:
        return gz
    candidate = Path("/opt/ros/jazzy/opt/gz_tools_vendor/bin/gz")
    if candidate.is_file():
        return str(candidate)
    return "gz"


def parse_fuel_uri(uri: str):
    """Return (host, owner_lower, raw_name_lower, decoded_name_lower) or None if not a Fuel model URI."""
    p = urlparse(uri)
    if p.netloc not in ("fuel.gazebosim.org", "fuel.ignitionrobotics.org"):
        return None
    parts = [s for s in p.path.split("/") if s]
    # Expected: ['1.0', '<owner>', 'models', '<model_name>'] (or without '1.0')
    try:
        idx = parts.index("models")
    except ValueError:
        return None
    if idx < 1 or idx + 1 >= len(parts):
        return None
    owner = parts[idx - 1].lower()
    raw_name = parts[idx + 1]
    return p.netloc, owner, raw_name.lower(), unquote(raw_name).lower()


def find_cached_model_sdf(uri: str) -> Path | None:
    """Return path to cached model.sdf if present in ~/.gz/fuel, else None."""
    parsed = parse_fuel_uri(uri)
    if parsed is None:
        return None
    host, owner, raw_name, decoded_name = parsed
    for name in dict.fromkeys((raw_name, decoded_name)):
        model_dir = FUEL_ROOT / host / owner / "models" / name
        if model_dir.is_dir():
            sdfs = sorted(model_dir.glob("*/model.sdf"))
            if sdfs:
                return sdfs[-1]
    return None


def extract_fuel_uris(sdf_path: Path) -> list[str]:
    text = sdf_path.read_text(encoding="utf-8", errors="ignore")
    seen, out = set(), []
    for m in URI_RE.finditer(text):
        u = m.group(1).strip()
        if parse_fuel_uri(u) is not None and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: prefetch_models.py <world.sdf>", file=sys.stderr)
        return 2

    world_path = Path(sys.argv[1])
    if not world_path.is_file():
        print(f"[prefetch] World file not found: {world_path}", file=sys.stderr)
        return 1

    print(f"[prefetch] Checking Fuel models for {world_path.name}...", flush=True)
    queue = deque(extract_fuel_uris(world_path))
    visited = set(queue)
    downloaded = 0
    total_checked = 0

    gz_bin = find_gz_bin()
    while queue:
        uri = queue.popleft()
        total_checked += 1
        sdf = find_cached_model_sdf(uri)
        if sdf is None:
            label = unquote(uri.rsplit("/", 1)[-1])
            print(
                f"[prefetch] Downloading missing model ({downloaded + 1}, {len(queue)} remaining in queue): {label} ...",
                flush=True,
            )
            res = subprocess.run(
                [gz_bin, "fuel", "download", "-t", "model", "-u", uri],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if res.returncode != 0:
                print(f"[prefetch] WARN: failed to download {uri}:\n{res.stdout}", file=sys.stderr, flush=True)
                continue
            downloaded += 1
            sdf = find_cached_model_sdf(uri)

        if sdf is not None:
            for nested in extract_fuel_uris(sdf):
                if nested not in visited:
                    visited.add(nested)
                    queue.append(nested)

    if downloaded == 0:
        print(f"[prefetch] All {total_checked} Fuel models for {world_path.name} are already cached.", flush=True)
    else:
        print(
            f"[prefetch] Downloaded {downloaded} missing model(s) ({total_checked} total). Ready to launch.",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
