"""Spec item 4: the integration guide matches the real server."""
import re
from pathlib import Path

DOC = (Path(__file__).resolve().parents[1] / "documentation" / "INTEGRATION.md").read_text()


def test_guide_names_no_node_server():
    assert "3000" not in DOC and "npm " not in DOC and "Express" not in DOC


def test_every_listed_endpoint_exists():
    from app import app
    norm = lambda p: re.sub(r"\{[^}]*\}", "{}", p)
    paths = {norm(p) for p in app.openapi()["paths"]}
    listed = set(re.findall(r"`(?:GET |POST |PATCH |DELETE )?(/api/[A-Za-z0-9_/{}\-]+)", DOC))
    missing = sorted(p for p in listed if norm(p) not in paths)
    assert not missing, f"guide lists endpoints the server does not have: {missing}"
