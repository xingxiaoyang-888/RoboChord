"""Regression checks for the standalone, offline HTML report."""

import base64
import hashlib
import json
import re
from dataclasses import replace
from importlib.resources import files

from robochord import Agent, Chunked, Observation
from robochord.envs import Tabletop
from robochord.episode import Decision
from robochord.models import DemoPolicy


def test_viewer_script_is_authorized_by_its_own_csp():
    # Browsers normalize CRLF to LF before computing inline script hashes.
    html = files("robochord").joinpath("report.html").read_text(encoding="utf-8")
    (script,) = re.findall(r"<script>(.*?)</script>", html, re.DOTALL)
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode("ascii")
    assert f"script-src 'sha256-{digest}'" in html
    assert "default-src 'none'" in html
    assert html.count("__EPISODE__") == 1
    ids = re.findall(r'\bid="([^"]+)"', html)
    assert len(ids) == len(set(ids))
    assert set(re.findall(r'(?:by|text)\("([^"]+)"', script)) <= set(ids)


def test_viewer_controls_and_labels_resolve_offline():
    html = files("robochord").joinpath("report.html").read_text(encoding="utf-8")
    ids = set(re.findall(r'\bid="([^"]+)"', html))
    panels = re.findall(r'aria-controls="([^"]+)"', html)
    assert set(panels) == {"overview", "decision", "observation", "run-info"}
    assert set(panels) <= ids
    for labels in re.findall(r'aria-labelledby="([^"]+)"', html):
        assert set(labels.split()) <= ids
    # Opening a saved report must not depend on a CDN or external stylesheet.
    assert not re.search(r'<(?:script|link|img)\b[^>]*(?:src|href)="https?://', html, re.I)


def test_failure_report_preserves_last_observation_and_escapes_error(tmp_path):
    with Agent(DemoPolicy(), Chunked(3), Tabletop()) as agent:
        run = agent.run("Sort")
    error = '</script><img src="https://example.invalid/" onerror="alert(1)">'
    failed = replace(
        run,
        initial=Observation({"message": error}),
        steps=(),
        decisions=(Decision(model_calls=1, proposed=0, elapsed_ms=0.2),),
        stop="error",
        error=error,
    )
    report = tmp_path / "failure.html"
    failed.report(report)
    html = report.read_text(encoding="utf-8")
    assert error not in html
    assert html.count("</script>") == 2
    serialized = html.split('id="trace" type="application/json">')[1].split("</script>")[0]
    assert json.loads(serialized) == failed.as_dict(images=True)
