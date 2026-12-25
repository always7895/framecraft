"""Entry points of real, tiny packages on sys.path."""
import json
import shutil

import pytest
from conftest import moving, needs_ffmpeg
from pydantic import ValidationError
from test_assembler import needs_font
from test_autopilot import brief

from framecraft import cli, doctor, plugins
from framecraft.audio.tts import PROVIDERS
from framecraft.audio.voiceover import Segment, provider
from framecraft.backends.registry import BACKENDS, backend, known
from framecraft.export.bundle import EXPORTERS
from framecraft.media import sha256_file
from framecraft.pipeline.autopilot import Autopilot
from framecraft.publish.platforms import PLATFORMS, pick
from framecraft.sources.base import SOURCES, Fetch, SourceError, fetch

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

import shutil
from pathlib import Path
from framecraft.backends.base import BackendError
from framecraft.export.base import Exporter
from framecraft.sources.base import Download, MediaSource
class Clips(MediaSource):
    """ref: USE, a space, and the file to deliver."""
    name = "my-clips"
    calls = 0
    def fetch(self, ref, folder):
        Clips.calls += 1
        use, file = ref.split(" ", 1)
        if use == "down":
            raise BackendError("the site is down")
        if use == "crash":
            raise RuntimeError("s3cret")
        if use == "outside":
            return Download(path=file)
        return Download(path=shutil.copy(file, folder / "clip.mp4"), commercial_use=use, license_id="CC-BY-4.0", creator="Maker", source_url="https://example.com/v")
class Text(Exporter):
    name = "my-text"
    def write(self, edit, folder):
        (folder / "cuts.txt").write_text("\\n".join(f"{s.id} {s.first} {s.trim} {s.frames} {s.media.url}" for s in edit.shots), encoding="utf-8")
        return "cuts.txt"
    def lost(self, edit):
        return [{"feature": "tracks", "detail": str(len(edit.stems))}]
'''


@pytest.fixture
def install(tmp_path, monkeypatch):
    """install(package, entry_points.txt): put a package on the path and scan again. The registries are restored afterwards."""
    tables = [(t, dict(t)) for t in (BACKENDS, PROVIDERS, PLATFORMS, SOURCES, EXPORTERS)]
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
[framecraft.sources]
my-clips = fc_test_plugin:Clips
[framecraft.exporters]
my-text = fc_test_plugin:Text
"""


def test_plugins_of_all_five_groups_work(install, tmp_path, capsys):
    install("good", GOOD)
    assert known("my-render") == "my-render" and backend("my-render", tmp_path).name == "my-render"
    assert provider(Segment(id="a", shot_id="a", text="hi", provider="my-voice")).name == "my-voice" and pick("my-post") == ["my-post"] and "my-post" in pick("all")
    assert cli.main(["backends"]) == 0 and "my-render" in json.loads(capsys.readouterr().out)
    cli.main(["doctor"])
    text = capsys.readouterr().out
    assert all(f"plugin {x}" in text for x in ("my-render", "my-voice", "my-post", "my-clips", "my-text")) and "framecraft.tts from good 0.1" in text
    assert "framecraft.sources from good 0.1; its licence claims count as unknown" in text and "framecraft.exporters from good 0.1" in text
    assert set(SOURCES) == {"my-clips"} and set(EXPORTERS) == {"otio", "fcpxml", "opencut", "remotion", "my-text"}


def test_taken_names_and_broken_plugins_are_reported_and_left_out(install, capsys):
    before = dict(BACKENDS)
    install("one", "[framecraft.backends]\nprocedural = fc_test_plugin:RENDER\nauto = fc_test_plugin:RENDER\ntwice = fc_test_plugin:RENDER\nother-name = fc_test_plugin:RENDER\n"
                   "half = fc_test_plugin:HALF\nbroken = fc_test_broken:X\ngone = fc_test_nowhere:X\nwrong = fc_test_plugin:Voice\n"
                   "[framecraft.publishers]\nall = fc_test_plugin:Post\n[framecraft.sources]\npexels = fc_test_plugin:Clips\nno-source = fc_test_plugin:Text\n"
                   "[framecraft.exporters]\notio = fc_test_plugin:Text\n")
    install("two", "[framecraft.backends]\ntwice = fc_test_plugin:RENDER\n")
    got = {(p.name, p.package): p for p in plugins.load()}
    assert BACKENDS == before and len(got) == 13 and SOURCES == {} and not [p for p in got.values() if p.status == "ok"]
    assert {k for (k, _), p in got.items() if p.status == "conflict"} == {"procedural", "auto", "twice", "all", "pexels", "otio"} and ("twice", "two 0.1") in got
    why = {k: p.detail for (k, _), p in got.items()}
    assert "calls itself 'my-render'" in why["other-name"] and "does not implement plan, submit" in why["half"] and "Backend" in why["wrong"]
    assert why["no-source"] == "has no MediaSource class"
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


def test_fetch_in_a_brief(install):
    shot = {"picture": "p", "cause": "c", "seconds": 1, "fetch": {"plugin": "my-clips", "ref": "allowed a.mp4"}}
    with pytest.raises(ValidationError, match="unknown source plugin my-clips; installed: none"):
        brief(shots=[shot])
    plugins._found = None
    install("good", GOOD)
    assert json.loads(brief(shots=[shot]).model_dump_json())["shots"][0]["fetch"]["plugin"] == "my-clips" and '"fetch"' not in brief().model_dump_json()
    for bad in ({"source": "a.mp4"}, {"stock_query": "sea"}, {"engine": "procedural"}):
        with pytest.raises(ValidationError, match="do not apply"):
            brief(shots=[{**shot, **bad}])
    for ref in ("--exec=calc", "-", "", " x", "a\nb", "a\0b"):
        with pytest.raises(ValidationError):
            Fetch(plugin="my-clips", ref=ref)


@needs_ffmpeg
@pytest.mark.parametrize("claim, recorded", [("allowed", "unknown"), ("unknown", "unknown"), ("forbidden", "forbidden")])
def test_a_source_plugin_never_clears_a_clip(install, make_video, claim, recorded):
    install("good", GOOD)
    plugins.load()
    clip = make_video(moving(10, 64, 64))
    want = Fetch(plugin="my-clips", ref=f"{claim} {clip}", in_s=0.2)
    c = fetch(want)
    assert c.rights["commercial_use"] == recorded and c.rights["license_id"] == "CC-BY-4.0" and c.rights["creator"] == "Maker" and c.source.in_s == 0.2 and c.provider == "my-clips"
    assert ('reported commercial use "allowed"' in c.caveat) == (claim == "allowed")
    n = SOURCES["my-clips"].calls
    assert fetch(want) == c and SOURCES["my-clips"].calls == n  # kept, and still not cleared
    c.source.path.write_bytes(b"damaged")
    assert sha256_file(fetch(want).source.path) == sha256_file(clip) and SOURCES["my-clips"].calls == n + 1


@needs_ffmpeg
def test_a_source_plugin_that_fails_is_explained(install, tmp_path, make_video):
    install("good", GOOD)
    plugins.load()
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"x")
    for ref, why in (("down x", "my-clips: the site is down"), ("crash x", "my-clips: failed with RuntimeError"), (f"outside {make_video(moving(5, 64, 64))}", "into its folder"),
                     (f"allowed {junk}", "cannot be decoded"), (f"free {junk}", "failed with ValidationError")):
        with pytest.raises(SourceError, match=why) as e:
            fetch(Fetch(plugin="my-clips", ref=ref))
        assert "s3cret" not in str(e.value)
    shot = {"picture": "p", "cause": "c", "seconds": 1, "fetch": {"plugin": "my-clips", "ref": "down x"}}
    r = Autopilot(brief(shots=[shot]), tmp_path / "o").run()
    assert (r["error_code"], r["stages"][-1]["name"], r["stages"][-1]["detail"]) == ("SOURCE_UNAVAILABLE", "routing", "my-clips: the site is down")


@needs_ffmpeg
@needs_font
def test_only_the_brief_can_clear_a_fetched_clip_and_nothing_lifts_forbidden(install, tmp_path, make_video):
    install("good", GOOD)
    clip = shutil.copy(make_video(moving(40, 540, 960)), tmp_path / "c.mp4")
    fx = {"picture": "p", "cause": "c", "seconds": 1, "params": {"effect": "ribbons"}}

    def run(claim, **more):
        b = brief(shots=[{"picture": "p", "cause": "c", "seconds": 1.5, "fetch": {"plugin": "my-clips", "ref": f"{claim} {clip}"}}, fx], **more)
        r = Autopilot(b, tmp_path / "o").run()
        record = {a["asset_id"]: a for a in json.loads((tmp_path / "o/provenance.json").read_text(encoding="utf-8"))["assets"]}
        return r["error_code"], record["shot-02"]["commercial_use"], record["film-A"]["commercial_use"], record["shot-02"], r

    mine = {"assets": [{"asset_id": "shot-02", "commercial_use": "allowed", "attribution": "by me"}]}
    code, clip_use, film_use, asset, r = run("allowed")
    assert (code, clip_use, film_use) == ("RIGHTS_BLOCKED", "unknown", "unknown") and "shot-02: commercial use unknown" in r["stages"][-1]["detail"]
    assert asset["provider"] == "my-clips" and asset["origin"] == "provided" and "counts as unknown" in asset["caveat"]
    # a declaration that does not say "allowed" is not one
    assert run("allowed", assets=[{"asset_id": "shot-02", "license_id": "MIT"}])[:3] == ("RIGHTS_BLOCKED", "unknown", "unknown")
    code, clip_use, film_use, asset, r = run("allowed", **mine)
    assert (code, clip_use, film_use, r["status"]) == ("", "allowed", "allowed", "HOLD") and asset["attribution"] == "by me" and asset["creator"] == "Maker"
    assert run("forbidden", **mine)[:3] == ("RIGHTS_BLOCKED", "forbidden", "forbidden")
    assert run("unknown", assets=[{"asset_id": "shot-02", "commercial_use": "forbidden"}])[:3] == ("RIGHTS_BLOCKED", "forbidden", "forbidden")


@needs_ffmpeg
def test_an_exporter_plugin_is_called_by_name(install, tmp_path, make_video, capsys):
    install("good", GOOD)
    clip = make_video(moving(20, 64, 36))
    tl = tmp_path / "t.json"
    tl.write_text(json.dumps({"width": 64, "height": 36, "total_frames": 10, "cuts": [{"id": "a", "first": 0, "last": 9, "source": str(clip), "trim": 4}]}), encoding="utf-8")
    assert cli.main(["export", str(tl), "--out", str(tmp_path / "e"), "--to", "my-text,otio"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["files"] == {"my-text": "cuts.txt", "otio": "t.otio"} and {"formats": "my-text", "feature": "tracks", "detail": "0"} in r["lost"]
    assert (tmp_path / "e/cuts.txt").read_text(encoding="utf-8").startswith("a 0 4 10 media/")
