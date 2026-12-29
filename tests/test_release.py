from pathlib import Path

import pytest


@pytest.mark.parametrize("version", ["v999.0.0", "v999.0.0-pre.1"])
def test_rebuild_keeps_one_version_column_and_the_site_percentage_format(monkeypatch, version):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from release import SCORE_ROWS, edit_html, edit_readme

    scores = dict.fromkeys(SCORE_ROWS.values(), 0.5)
    scores["bscore"] = -0.123
    html = edit_html((root / "web/index.html").read_text(encoding="utf-8"), version, scores)
    readme, table = edit_readme((root / "README.md").read_text(encoding="utf-8"), version, scores)

    assert edit_html(html, version, scores) == html
    assert edit_readme(readme, version, scores) == (readme, table)
    assert html.count(f'<th scope="col">{version}</th>') == 1
    assert html.count("<td>−12.3%</td>") == 1
    assert table.count(f"`{version}`") == 1
    assert "−12.3% |" in table
