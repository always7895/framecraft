"""Entry points of real, tiny packages on sys.path."""
import json

import pytest

from framecraft import cli, doctor, plugins
from framecraft.audio.tts import PROVIDERS
from framecraft.audio.voiceover import Segment, provider
from framecraft.backends.registry import BACKENDS, backend, known
from framecraft.publish.platforms import PLATFORMS, pick

CODE = '''
from framecraft.audio.tts import SilentStubTTSProvider
from framecraft.backends.procedural import ProceduralBackend
from framecraft.backends.registry import Backend, known
from framecraft.publish import Meta
from framecraft.publish.platforms import Bilibili
known("procedural")  # using FrameCraft while it loads the plugin is fine
class Render(ProceduralBackend):
    name = "my-render"
RENDER = Backend("", Render, "local CPU", "nothing", free=True, commercial_use="allowed")
class Voice(SilentStubTTSProvider):
    name = "my-voice"
class Post(Bilibili):
    name = title = "my-post"
class Half(ProceduralBackend.__mro__[1]):
    name = "half"
HALF = Backend("", Half, "cloud", "nothing")
'''


@pytest.fixture
def install(tmp_path, monkeypatch):
    """install(package, entry_points.txt): put a package on the path and scan again. The registries are restored afterwards."""
    tables = [(t, dict(t)) for t in (BACKENDS, PROVIDERS, PLATFORMS)]
    monkeypatch.setattr(plugins, "_found", None)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "fc_test_plugin.py").write_text(CODE, encoding="utf-8")
    (tmp_path / "fc_test_broken.py").write_text("raise SystemExit('s3cret')", encoding="utf-8")

    def make(package, points):
        d = tmp_path / f"{package}-0.1.dist-info"
        d.mkdir()
        (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {package}\nVersion: 0.1\n", encoding="utf-8")
        (d / "entry_points.txt").write_text(points, encoding="utf-8")

    yield make
    for table, before in tables:
        table.clear()
        table.update(before)


GOOD = """[framecraft.backends]
my-render = fc_test_plugin:RENDER
[framecraft.tts]
my-voice = fc_test_plugin:Voice
[framecraft.publishers]
my-post = fc_test_plugin:Post
"""


def test_plugins_of_all_three_groups_work(install, tmp_path, capsys):
    install("good", GOOD)
    assert known("my-render") == "my-render" and backend("my-render", tmp_path).name == "my-render"
    assert provider(Segment(id="a", shot_id="a", text="hi", provider="my-voice")).name == "my-voice" and pick("my-post") == ["my-post"] and "my-post" in pick("all")
    assert cli.main(["backends"]) == 0 and "my-render" in json.loads(capsys.readouterr().out)
    cli.main(["doctor"])
    text = capsys.readouterr().out
    assert all(f"plugin {x}" in text for x in ("my-render", "my-voice", "my-post")) and "framecraft.tts from good 0.1" in text


def test_taken_names_and_broken_plugins_are_reported_and_left_out(install, capsys):
    before = dict(BACKENDS)
    install("one", "[framecraft.backends]\nprocedural = fc_test_plugin:RENDER\nauto = fc_test_plugin:RENDER\ntwice = fc_test_plugin:RENDER\nother-name = fc_test_plugin:RENDER\n"
                   "half = fc_test_plugin:HALF\nbroken = fc_test_broken:X\ngone = fc_test_nowhere:X\nwrong = fc_test_plugin:Voice\n"
                   "[framecraft.publishers]\nall = fc_test_plugin:Post\n")
    install("two", "[framecraft.backends]\ntwice = fc_test_plugin:RENDER\n")
    got = {(p.name, p.package): p for p in plugins.load()}
    assert BACKENDS == before and len(got) == 10 and not [p for p in got.values() if p.status == "ok"]
    assert {k for (k, _), p in got.items() if p.status == "conflict"} == {"procedural", "auto", "twice", "all"} and ("twice", "two 0.1") in got
    why = {k: p.detail for (k, _), p in got.items()}
    assert "calls itself 'my-render'" in why["other-name"] and "does not implement plan, submit" in why["half"] and "Backend" in why["wrong"]
    assert why["broken"] == "does not load: SystemExit" and "ModuleNotFoundError" in why["gone"]
    rows = {r["check"]: r for r in doctor.plugin_list()}
    assert rows["plugin broken"]["status"] == "warning" and "s3cret" not in json.dumps(rows)
    with pytest.raises(ValueError, match="unknown engine twice"):
        known("twice")


def test_no_plugins_is_normal(monkeypatch):
    monkeypatch.setattr(plugins, "_found", [])
    assert doctor.plugin_list()[0]["detail"] == "none installed"


def test_doctor_shows_planner_and_stock_settings_without_values(monkeypatch):
    monkeypatch.setenv("PEXELS_API_KEY", "s3cret")
    monkeypatch.setenv("FRAMECRAFT_LLM_BASE_URL", "https://private.example.com/v1")
    rows = {r["check"]: r for r in doctor.keys()}
    assert rows["stock pexels"]["status"] == "ok" and rows["stock pixabay"]["status"] == "info"
    assert "FRAMECRAFT_LLM_BASE_URL set, FRAMECRAFT_LLM_MODEL not set" in rows["planner llm"]["detail"]
    assert "s3cret" not in json.dumps(rows) and "private" not in json.dumps(rows)
