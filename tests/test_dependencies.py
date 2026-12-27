"""The two documented install routes must give the same, working app.

``uv.lock`` is the only place versions are chosen; ``requirements.txt`` is
exported from it. These checks need neither uv nor a network connection.
"""

import importlib.util
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PROJECT = "pinecone-rag-chatbot"
EXPORT = "uv export -q --locked --no-hashes --no-emit-project --no-annotate -o requirements.txt"


def locked_runtime_versions():
    """Return {name: version} for everything the app needs, without dev extras."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    packages = {package["name"]: package for package in lock["package"]}
    versions, seen = {}, set()
    queue = [(PROJECT, None)]
    while queue:
        name, extra = queue.pop()
        if (name, extra) in seen:
            continue
        seen.add((name, extra))
        package = packages[name]
        versions[name] = package["version"]
        if extra is None:
            dependencies = package.get("dependencies", [])
        else:
            dependencies = package["optional-dependencies"][extra]
        for dependency in dependencies:
            queue.append((dependency["name"], None))
            queue.extend((dependency["name"], e) for e in dependency.get("extra", []))
    del versions[PROJECT]
    return versions


def test_requirements_pin_exactly_what_uv_lock_resolves():
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    entries = [line for line in lines if line and not line.startswith("#")]
    pins = {}
    for entry in entries:
        match = re.fullmatch(r"([a-z0-9-]+)==([^\s;]+)(?: ; .+)?", entry)
        assert match, f"not an exact pin: {entry!r}"
        pins[match[1]] = match[2]

    assert pins == locked_runtime_versions(), f"Do not edit requirements.txt by hand. Run: {EXPORT}"


def test_app_imports_with_the_installed_packages():
    """Uses the real SDKs: other tests fake them, which hid an openai/httpx clash.

    Importing the app builds the OpenAI and Pinecone clients but sends nothing.
    """
    missing = [m for m in ("fastapi", "openai", "pinecone") if not importlib.util.find_spec(m)]
    if missing:
        pytest.skip(f"app dependencies not installed: {', '.join(missing)}")

    env = {**os.environ, "OPENAI_API_KEY": "not-a-real-key", "PINECONE_API_KEY": "not-a-real-key"}
    result = subprocess.run(
        [sys.executable, "-c", "import main"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
