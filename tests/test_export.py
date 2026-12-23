"""Exports are read back with nothing but the standard library, and every cut is computed again from what the file says."""
import json
import re
import shutil
import wave
from fractions import Fraction
from urllib.parse import unquote
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from conftest import ROOT, moving, needs_ffmpeg
from test_assembler import needs_font

from framecraft import cli
from framecraft.export.base import Edit, Media, Shot, Stem
from framecraft.export.bundle import export
from framecraft.export.fcpxml import document
from framecraft.export.otio import timeline as otio
from framecraft.media import probe, run, sha256_file, tool
from framecraft.post.master_assembler import Timeline

EVIL = 'a "b" <c> & \'d\' ]]> \x0b\ud800 雨&amp;\n'


def edit(**kw):
    a, b = (Media(name=n, url=u, frames=90, width=w, height=360) for n, u, w in (("A & B.mp4", "media/A%20%26%20B.mp4", 640), ("b.mp4", "media/b.mp4", 360)))
    wavs = [Stem(role=r, media=Media(name=f"{r}.wav", url=f"audio/{r}.wav", frames=70, channels=c)) for r, c in (("voiceover", 1), ("bed", 2), ("foley", 2))]
    return Edit(**{"name": EVIL, "fps": 24, "width": 640, "height": 360, "total_frames": 70, "stems": wavs, "shots": (
        Shot(id=EVIL, first=0, frames=31, trim=7, media=a), Shot(id="b", first=31, frames=1, trim=0, media=b), Shot(id="c", first=32, frames=38, trim=52, media=a)), **kw})


def cuts(e):
    return [(s.first, s.trim, s.frames, s.media.url) for s in e.shots]


# What Apple's DTD of version 1.10 allows for the elements that are written: children in order, required and optional attributes
DTD = {
    "fcpxml": (["resources", "library"], {"version"}, set()),
    "resources": (["format", "asset"], set(), set()),
    "format": ([], {"id"}, {"name", "frameDuration", "fieldOrder", "width", "height", "colorSpace"}),
    "asset": (["media-rep"], {"id"}, {"name", "uid", "start", "duration", "hasVideo", "format", "hasAudio", "videoSources", "audioSources", "audioChannels", "audioRate"}),
    "media-rep": ([], {"src"}, {"kind", "sig", "suggestedFilename"}),
    "library": (["event"], set(), {"location", "colorProcessing"}),
    "event": (["project"], set(), {"name", "uid"}),
    "project": (["sequence"], set(), {"name", "uid", "id", "modDate"}),
    "sequence": (["spine"], {"format"}, {"duration", "tcStart", "tcFormat", "audioLayout", "audioRate", "renderFormat", "keywords"}),
    "spine": (["asset-clip"], set(), {"lane", "offset", "name", "format"}),
    "asset-clip": (["adjust-conform", "asset-clip"], {"ref"}, {"lane", "offset", "name", "start", "duration", "enabled", "srcEnable", "format", "tcFormat", "audioRole",
                                                                "videoRole"}),
    "adjust-conform": ([], set(), {"type"}),
}
VALUES = {"srcEnable": {"all", "audio", "video"}, "tcFormat": {"DF", "NDF"}, "kind": {"original-media", "proxy-media"}, "audioLayout": {"mono", "stereo", "surround"},
          "type": {"fit", "fill", "none"}}


def check_fcpxml(text):
    """The rules above, ids and references, and that every time is a whole number of frames. Returns (root, seconds -> frames)."""
    assert text.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n<fcpxml version="1.10">')
    root = ET.fromstring(text)
    ids = [x.get("id") for x in root.find("resources")]
    assert len(set(ids)) == len(ids)
    fps = 1 / Fraction(root.find("resources/format").get("frameDuration")[:-1])

    def frames(value):
        assert re.fullmatch(r"\d+(/\d+)?s", value)
        n = Fraction(value[:-1]) * fps
        assert n.denominator == 1
        return int(n)

    for x in root.iter():
        children, needed, optional = DTD[x.tag]
        assert needed <= set(x.keys()) <= needed | optional, x.tag
        if x.tag != "resources":
            order = [children.index(c.tag) for c in x]
            assert order == sorted(order)
        for k, v in x.items():
            assert v in VALUES.get(k, {v})
            if k in ("duration", "start", "offset", "tcStart", "frameDuration"):
                frames(v)
        if x.tag in ("asset-clip", "sequence", "asset"):
            assert x.get("ref", ids[0]) in ids and x.get("format", ids[0]) in ids
    assert [len(root.findall(p)) for p in ("library", "library/event", "library/event/project", ".//sequence", "library/event/project/sequence/spine")] == [1] * 5
    return root, frames


def read_fcpxml(text):
    root, frames = check_fcpxml(text)
    src = {a.get("id"): (a.find("media-rep").get("src"), frames(a.get("duration"))) for a in root.iter("asset")}
    shots, tracks = [], {}
    for c in root.find(".//spine"):
        start, n = frames(c.get("start")), frames(c.get("duration"))
        assert start + n <= src[c.get("ref")][1] and c.get("srcEnable") == "video"
        shots.append((frames(c.get("offset")), start, n, src[c.get("ref")][0]))
        for a in c.findall("asset-clip"):  # a connected clip is placed on the clock of the clip it hangs on
            assert int(a.get("lane")) < 0 and a.get("srcEnable") == "audio"
            tracks[a.get("name")] = (frames(a.get("offset")) - start + shots[-1][0], frames(a.get("duration")), src[a.get("ref")][0], a.get("audioRole"))
    return shots, tracks, frames(root.find(".//sequence").get("duration"))


def read_otio(d):
    """Cuts of every track. In OTIO a clip stands where the ones before it end."""
    assert d["OTIO_SCHEMA"] == "Timeline.1" and d["tracks"]["OTIO_SCHEMA"] == "Stack.1"
    out = {}
    for t in d["tracks"]["children"]:
        assert t["OTIO_SCHEMA"] == "Track.1" and t["kind"] in ("Video", "Audio")
        at, rows = 0, []
        for c in t["children"]:
            ref = c["media_reference"]
            assert c["OTIO_SCHEMA"] == "Clip.1" and ref["OTIO_SCHEMA"] == "ExternalReference.1"
            (start, n), (_, have) = ([r[k]["value"] for k in ("start_time", "duration")] for r in (c["source_range"], ref["available_range"]))
            for r in (c["source_range"], ref["available_range"]):
                assert r["OTIO_SCHEMA"] == "TimeRange.1" and all(r[k]["OTIO_SCHEMA"] == "RationalTime.1" and r[k]["rate"] == 24 for k in ("start_time", "duration"))
            assert start == int(start) and start + n <= have
            rows.append((at, int(start), int(n), ref["target_url"]))
            at += int(n)
        out[t["name"]] = (t["kind"], rows, at)
    return out


def test_cuts_come_back_without_an_error_and_names_cannot_break_out():
    e = edit()
    shots, tracks, total = read_fcpxml(document(e))
    assert shots == cuts(e) and total == 70
    assert tracks == {"voiceover": (0, 70, "audio/voiceover.wav", "dialogue"), "bed": (0, 70, "audio/bed.wav", "music"), "foley": (0, 70, "audio/foley.wav", "effects")}
    back = read_otio(json.loads(json.dumps(otio(e))))
    assert back == {"picture": ("Video", cuts(e), 70), **{r: ("Audio", [(0, 0, 70, f"audio/{r}.wav")], 70) for r in ("voiceover", "bed", "foley")}}
    root = ET.fromstring(document(e))
    json.dumps(otio(e), ensure_ascii=False).encode()  # fails on half a surrogate pair, as OpenTimelineIO does
    assert root.find(".//project").get("name") == root.find(".//spine/asset-clip").get("name") == e.name == otio(e)["name"] == EVIL.replace("\x0b", "").replace("\ud800", "")
    assert len(list(root.iter())) == len(list(ET.fromstring(document(e.model_copy(update={"name": "x"}))).iter()))


@pytest.mark.parametrize("fps", [1, 15, 24, 25, 30, 48, 60])
def test_fcpxml_times_are_exact_at_every_rate(fps):
    assert read_fcpxml(document(edit(fps=fps)))[0] == cuts(edit())


@pytest.fixture
def film(make_video, tmp_path):
    """A timeline with everything an editor cannot take, its clips in folders with speaking names, and three sound files."""
    d = tmp_path / "Private Client"
    for n in ("one", "two"):
        (d / n).mkdir(parents=True)
    a, b = d / "one/clip & 雨.mp4", d / "two/clip & 雨.mp4"
    shutil.copy(make_video(moving(40, 64, 36)), a)
    shutil.copy(make_video(moving(30, 36, 64)), b)
    for name, seconds, hz in (("voice", 1.5, 300), ("bed", 2.5, 100), ("foley", 2.5, 900), ("short", 0.7, 200)):
        run([tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", f"sine=frequency={hz}", "-t", str(seconds), "-metadata", f"comment={d}", str(d / f"{name}.wav")])
    (d / "words.json").write_text(json.dumps({"timing_source": "manual", "words": [{"word": "Rain ", "start_s": 0.1, "end_s": 0.4, "segment_id": "s"},
                                                                                {"word": "falls", "start_s": 0.4, "end_s": 1, "segment_id": "s"}]}), encoding="utf-8")
    table = d / "client.cube"
    table.write_text("LUT_3D_SIZE 2\n" + "\n".join(f"{r} {g} {b}" for b in (0, 1) for g in (0, 1) for r in (0, 1)), encoding="utf-8")
    data = {"width": 64, "height": 36, "fps": 24, "total_frames": 60, "audio": str(d / "bed.wav"), "look": {"lut": str(table), "grain": 1}, "cuts": [
        {"id": "s1", "first": 0, "last": 19, "source": str(a), "trim": 3}, {"id": "s2", "first": 20, "last": 44, "source": str(b), "trim": 5, "transition": {"kind": "flash"}},
        {"id": "s3", "first": 45, "last": 59, "source": str(a), "trim": 25, "enter": "punch"}], "cards": [
        {"text": "Title", "first": 2, "last": 9, "position": "top"},
        {"mode": "karaoke", "words": str(d / "words.json"), "first": 0, "last": 59, "preset": "bold_pop", "second_line": "下雨"}]}
    f = tmp_path / "film.timeline.json"
    f.write_text(json.dumps(data), encoding="utf-8")
    return f, d


@needs_ffmpeg
def test_the_export_is_complete_relative_and_honest(film, tmp_path, capsys):
    f, d = film
    out = tmp_path / "for the editor"
    args = ["export", str(f), "--out", str(out), "--voice", str(d / "voice.wav"), "--bed", str(d / "bed.wav"), "--foley", str(d / "foley.wav")]
    assert cli.main(args) == 0
    r = json.loads(capsys.readouterr().out)
    assert r == json.loads((out / "export_report.json").read_text(encoding="utf-8")) and r["files"] == {"otio": "film.otio", "fcpxml": "film.fcpxml"}
    want = [(0, 3, 20), (20, 5, 25), (45, 25, 15)]
    shots, tracks, _ = read_fcpxml((out / "film.fcpxml").read_text(encoding="utf-8"))
    back = read_otio(json.loads((out / "film.otio").read_text(encoding="utf-8")))
    assert [s[:3] for s in shots] == [s[:3] for s in back["picture"][1]] == want and [s[3] for s in shots] == [s[3] for s in back["picture"][1]]
    assert [(c["film"][0], c["source"][0], c["film"][1] - c["film"][0] + 1) for c in r["cuts"]] == want
    # every address is relative, exists, and is the right clip although both have one name
    assert all(not re.match(r"[a-z]+:|/|\.\.", s[3]) for s in shots)
    assert [sha256_file(out / unquote(s[3])) for s in shots] == [sha256_file(c.source) for c in Timeline.model_validate_json(f.read_bytes()).cuts]
    # three sound tracks of the exact length, none of them a mix
    assert set(tracks) == {"voiceover", "bed", "foley"} and set(back) == {"picture", *tracks}
    for (_, _, url, _), hz in zip((tracks[k] for k in ("voiceover", "bed", "foley")), (300, 100, 900)):
        with wave.open(str(out / url)) as w:
            assert (w.getnframes(), w.getframerate()) == (120000, 48000)
            x = np.frombuffer(w.readframes(48000), "<i2").reshape(-1, w.getnchannels())[:, 0]
        assert abs(np.abs(np.fft.rfft(x)).argmax() - hz) <= 1
    assert (out / "film.srt").read_text(encoding="utf-8") == "1\n00:00:00,100 --> 00:00:01,250\nRain falls\n" and r["subtitles"] == "film.srt"
    # what is lost is said, and nothing is claimed
    lost = {x["feature"] for x in r["lost"]}
    assert {"captions bold_pop", "second caption line", "text card", "transition flash", "transition punch", "colour table", "grain", "sound mix"} <= lost
    assert next(x for x in r["lost"] if x["feature"] == "fill and crop") == {"formats": "otio", "feature": "fill and crop", "detail": "set these clips to fill the frame: s2"}
    assert r["lossless"] is False and set(r["opened_in"].values()) == {"not recorded"}
    # no path of this computer, in no file and in no form
    for p in (p for p in out.rglob("*") if p.is_file()):
        raw = p.read_bytes()
        assert b"Private" not in raw and tmp_path.name.encode() not in raw, p.name
    before = {p: sha256_file(p) for p in out.rglob("*") if p.is_file()}
    assert cli.main(args) == 0 and before == {p: sha256_file(p) for p in before}


@needs_ffmpeg
def test_absolute_paths_only_on_request(film, tmp_path, capsys):
    f, d = film
    out = tmp_path / "o"
    assert cli.main(["export", str(f), "--out", str(out), "--to", "fcpxml", "--bed", str(d / "bed.wav"), "--absolute-paths"]) == 0
    r = json.loads(capsys.readouterr().out)
    shots, tracks, _ = read_fcpxml((out / "film.fcpxml").read_text(encoding="utf-8"))
    assert r["paths"] == "absolute" and [s[3] for s in shots] == [c.source.as_uri() for c in Timeline.model_validate_json(f.read_bytes()).cuts]
    assert tracks["bed"][2] == (out / "audio/bed.wav").as_uri() and not (out / "media").exists() and not (out / "film.otio").exists()


@needs_ffmpeg
def test_refusals_and_repeated_music(film, tmp_path, capsys):
    f, d = film
    for args, why in (([], "needs separate tracks"), (["--to", "aaf", "--bed", str(d / "bed.wav")], "unknown export format aaf; choose otio, fcpxml"),
                      (["--bed", str(d / "none.wav")], "missing bed none.wav"),
                      (["--to", ",", "--bed", str(d / "bed.wav")], "at least one format")):
        assert cli.main(["export", str(f), "--out", str(tmp_path / "o"), *args]) == 1 and why in capsys.readouterr().err
    tl = Timeline.model_validate_json(f.read_bytes())
    short = tl.model_copy(update={"total_frames": 20, "cuts": tl.cuts[:1], "cards": (), "look": None})
    with pytest.raises(ValueError, match="would be cut off"):
        export(short, tmp_path / "o", stems={"voiceover": d / "voice.wav"})
    export(tl, tmp_path / "loop", stems={"bed": d / "short.wav"}, loop=True)
    export(tl, tmp_path / "once", stems={"bed": d / "short.wav"})
    ends = []
    for n in ("loop", "once"):
        with wave.open(str(tmp_path / n / "audio/bed.wav")) as w:
            w.setpos(96000)
            ends.append(np.abs(np.frombuffer(w.readframes(20000), "<i2")).max())
    assert ends[0] > 1000 and ends[1] == 0
    silent = export(short.model_copy(update={"audio": None}), tmp_path / "silent")
    assert silent["tracks"] == {} and silent["subtitles"] == "" and [x["feature"] for x in silent["lost"]] == ["picture size"]


@needs_ffmpeg
def test_a_clip_in_the_media_folder_is_never_overwritten(film, tmp_path):
    f, d = film
    tl = Timeline.model_validate_json(f.read_bytes())
    a, b = (tl.cuts[i].source for i in (0, 1))
    mine = tmp_path / "o/media" / a.name
    mine.parent.mkdir(parents=True)
    shutil.copy(b, mine)
    want = [sha256_file(a), sha256_file(b)]
    r = export(tl.model_copy(update={"audio": None, "cuts": (tl.cuts[0], tl.cuts[1].model_copy(update={"source": mine}), tl.cuts[2])}), tmp_path / "o")
    assert [sha256_file(tmp_path / "o/media" / c["media"]) for c in r["cuts"][:2]] == want


@needs_ffmpeg
@needs_font
def test_autopilot_films_bring_their_own_tracks_and_words(tmp_path, capsys):
    brief = json.loads((ROOT / "framecraft/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    voice = {"captions": {"preset": "bold_pop"}, "segments": [{"id": "a", "shot_id": "shot-02", "text": "Look here", "provider": "silent"}]}
    brief |= {"width": 540, "height": 960, "voiceover": voice}
    from framecraft.pipeline.autopilot import Autopilot, Brief
    pilot = Autopilot(Brief.model_validate(brief), tmp_path / "o")
    r = pilot.run()
    assert (tmp_path / "o/film_A.timeline.json").is_file(), r["stages"][-1]["detail"]
    assert cli.main(["export", str(tmp_path / "o/film_A.timeline.json"), "--out", str(tmp_path / "e")]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["name"] == "film_A" and r["tracks"] == {"voiceover": "audio/voiceover.wav", "bed": "audio/bed.wav"} and r["subtitles"] == "film_A.srt"
    shots, _, total = read_fcpxml((tmp_path / "e/film_A.fcpxml").read_text(encoding="utf-8"))
    assert [(s[0], s[0] + s[2] - 1) for s in shots] == [(t.first, t.last) for t in pilot.timing["A"].shots] and total == probe(tmp_path / "o/film_A.mp4")["frames"]
    assert "captions bold_pop" in {x["feature"] for x in r["lost"]}
