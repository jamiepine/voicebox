"""Every model carries a weights licence, and README's table matches it.

The licence badge on the Models page and in the engine picker comes from
``ModelConfig.licence`` via ``/models/status``; README's "Model licences"
table restates the same data and must not drift from it.
"""

import asyncio
import re
from pathlib import Path

from backend.backends import MODEL_LICENCES, get_all_model_configs, licence_allows_commercial_use

README = Path(__file__).resolve().parents[2] / "README.md"


def _readme_licence_rows() -> list[tuple[str, str, str]]:
    text = README.read_text(encoding="utf-8")
    match = re.search(r"^## Model licences\n(.*?)(?=^## )", text, re.M | re.S)
    assert match, "README.md is missing the '## Model licences' section"
    rows = []
    for line in match.group(1).splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] in ("Model", "") or set(cells[0]) <= {"-", ":"}:
            continue
        rows.append((cells[0], cells[1], cells[2]))
    return rows


def test_every_model_has_a_known_licence():
    for cfg in get_all_model_configs():
        assert cfg.licence in MODEL_LICENCES, f"{cfg.model_name} has unknown licence {cfg.licence!r}"


def test_omnivoice_is_flagged_non_commercial():
    omnivoice = [c for c in get_all_model_configs() if c.engine == "omnivoice"]
    assert omnivoice
    for cfg in omnivoice:
        assert licence_allows_commercial_use(cfg.licence) is False
        assert "non-commercial" in cfg.display_name


def test_readme_table_matches_backend():
    expected = [
        (cfg.display_name, cfg.licence, "Yes" if MODEL_LICENCES[cfg.licence] else "No")
        for cfg in get_all_model_configs()
    ]
    assert _readme_licence_rows() == expected


def test_model_status_exposes_licence():
    from backend.routes.models import get_model_status

    response = asyncio.run(get_model_status())
    by_name = {m.model_name: m for m in response.models}
    for cfg in get_all_model_configs():
        status = by_name[cfg.model_name]
        assert status.licence == cfg.licence
        assert status.commercial_use is MODEL_LICENCES[cfg.licence]
