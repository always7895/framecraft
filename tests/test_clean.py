import json
import os
import time

import pytest

from framecraft import clean, cli
from framecraft.media import sha256_file

OLD = time.time() - 40 * 86400


def put(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if isinstance(text, str) else json.dumps(text), encoding="utf-8")
    return path


def shot(clips, name, engine, ours=True):
    film = put(clips / f"{name}.mp4", name)
    put(clips / f"{name}.job.json", {"engine": engine})
    if ours:
        put(clips / f"{name}.done.json", {"job": "k", "clip": sha256_file(film)})


@pytest.fixture
def root(tmp_path):
    """Two projects, one on HOLD and one that failed, and a folder that is none. Everything is 40 days old."""
    root = tmp_path / "成片"
    a, b = root / "hold", root / "failed"
    put(a / "brief.json", {"id": "a", "audio": "somewhere/else/score_B.wav", "hooks": [{"source": {"path": "D:\\clips\\kept.mp4"}}]})
    put(a / "report.json", {"status": "HOLD", "stages": [{"name": "publish"}]})
    for f in ("film_A.mp4", "film_A.made.json", "film_A.timeline.json", "provenance.json", "publish_report_A.json", "report_A.png", "words_A.json", "voice/v1.wav",
              "publish/video.mp4", "publish/manifest.json", "publish/tiktok/post.json", "my notes.txt", "my.wav", "clips/mine.mp4"):
        put(a / f)
    for f in ("draft_A.mp4", "draft_report.json", "score_A.wav", "score_B.wav", "master_A.wav", "master_A.made.json", "film_A.0123abcd.part.mp4", "film_A.0123abcd.part.mp4.log",
              "report.json.0123abcd.tmp", "clips/paid.mp4.4711.part"):
        put(a / f)
    shot(a / "clips", "drawn", "procedural")
    shot(a / "clips", "kept", "procedural")          # a brief names it
    shot(a / "clips", "swapped", "procedural", ours=False)
    shot(a / "clips", "paid", "fal_video")
    fit = put(a / "clips/paid.fit.mp4", "fit")
    put(a / "clips/paid.fit.json", {"clip": sha256_file(fit)})
    put(b / "brief.json", {"id": "b"})
    put(b / "report.json", {"status": "FAIL", "stages": [{"name": "timing"}, {"name": "quality gates"}]})
    put(b / "film_A.mp4")
    put(root / "footage/master_A.wav")
    put(root / "footage/brief.json", {})             # a brief alone: autopilot has not worked here
    for p in root.rglob("*"):
        if p.is_file():
            os.utime(p, (OLD, OLD))
    return root


GONE = {"runs": {"hold/draft_A.mp4", "hold/draft_report.json", "failed/report.json"},
        "cache": {"hold/score_A.wav", "hold/master_A.wav", "hold/master_A.made.json", "hold/clips/drawn.mp4", "hold/clips/drawn.done.json", "hold/clips/drawn.job.json",
                  "hold/clips/paid.fit.mp4", "hold/clips/paid.fit.json"},
        "temp": {"hold/film_A.0123abcd.part.mp4", "hold/film_A.0123abcd.part.mp4.log", "hold/report.json.0123abcd.tmp", "hold/clips/paid.mp4.4711.part"}}


def files(root):
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def test_without_apply_it_lists_and_deletes_nothing(root, capsys):
    before = files(root)
    assert cli.main(["clean", str(root)]) == 0
    said = capsys.readouterr().out
    assert files(root) == before and "Nothing was deleted" in said and "15 files" in said
    for category, names in GONE.items():
        for n in names:
            assert any(line.startswith(category) and " B  " in line and line.endswith(str(root / n)) for line in said.splitlines()), n


def test_apply_deletes_exactly_the_list(root, capsys):
    before = files(root)
    assert cli.main(["clean", str(root), "--apply"]) == 0
    assert before - files(root) == set().union(*GONE.values()) and "Deleted 15 files" in capsys.readouterr().out
    assert cli.main(["clean", str(root), "--apply"]) == 0 and "Nothing to clean up" in capsys.readouterr().out


@pytest.mark.parametrize("category", GONE)
def test_one_category(root, category):
    before = files(root)
    assert cli.main(["clean", str(root), "--category", category, "--apply"]) == 0 and before - files(root) == GONE[category]


def test_age_counts_and_temp_files_of_today_stay(root, capsys):
    before = files(root)
    assert cli.main(["clean", str(root), "--days", "41", "--apply"]) == 0 and files(root) == before
    for f in ("master_A.wav", "film_A.0123abcd.part.mp4"):
        os.utime(root / "hold" / f)
    cli.main(["clean", str(root / "hold"), "--apply"])
    assert {"hold/master_A.wav", "hold/film_A.0123abcd.part.mp4"} <= files(root)
    cli.main(["clean", str(root / "hold"), "--days", "0", "--apply"])
    assert "hold/master_A.wav" not in files(root) and "hold/film_A.0123abcd.part.mp4" in files(root)  # a run may be writing it right now
    with pytest.raises(SystemExit):
        cli.main(["clean", str(root), "--days", "-1"])
    assert cli.main(["clean", str(root / "nowhere")]) == 1


@pytest.mark.parametrize("last, status", [("publish", "FAIL"), ("publish", "WAITING"), ("publish", "PASS")])
def test_the_report_of_an_approval_stays(root, last, status):
    f = put(root / "failed/report.json", {"status": status, "stages": [{"name": last}]})
    os.utime(f, (OLD, OLD))
    cli.main(["clean", str(root), "--apply"])
    assert f.is_file()


def test_downloads_only_when_named_and_never_receipts_or_ledgers(root, tmp_path):
    state = tmp_path / "state"  # FRAMECRAFT_STATE_DIR of the tests
    kept = [put(state / f) for f in ("receipts.json", "fal_ledger.json", "voice.json", "hardware.json", "locks/receipts", "stock/holiday.mp4")]
    cached = [put(state / f) for f in (f"stock/{'a' * 32}.mp4", f"stock/{'a' * 32}.json", f"stock/search-{'b' * 32}.json", f"stock/{'c' * 32}.77.part",
                                       "sources/web/0a/source.json", "sources/web/0a/clip.mp4")]
    for p in (*kept, *cached):
        os.utime(p, (OLD, OLD))
    cli.main(["clean", str(root), "--apply"])
    assert all(p.is_file() for p in (*kept, *cached))
    assert cli.main(["clean", str(root), "--category", "downloads", "--apply"]) == 0
    assert all(p.is_file() for p in kept) and not any(p.exists() for p in cached)


def test_a_linked_folder_is_not_followed(root, tmp_path):
    shot(tmp_path / "footage", "drawn", "procedural")
    try:
        os.symlink(tmp_path / "footage", root / "failed/clips", target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        import _winapi
        _winapi.CreateJunction(str(tmp_path / "footage"), str(root / "failed/clips"))  # needs no right, unlike a symbolic link
    assert not [x for x in clean.find(root, days=0) if "failed" in x.path.parts and "clips" in x.path.parts]


def test_a_file_that_cannot_be_deleted_is_reported(root, monkeypatch, capsys):
    def locked(self, *a, **k):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(clean.Path, "unlink", locked)
    assert cli.main(["clean", str(root), "--apply"]) == 1
    said = capsys.readouterr()
    assert "in use" in said.err and "Deleted 0 files" in said.out
