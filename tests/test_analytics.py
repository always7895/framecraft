import json

import pytest

from framecraft import cli
from framecraft.analytics.ingest import number, read_csv, summarize

STUDIO = """Content,Video title,Video publish time,Duration,Views,Average view duration,Average percentage viewed (%),Impressions,Impressions click-through rate (%)
Total,,,,"6,000",0:00:18,60.0,"50,000",4.1
vidA,How light moves A,"Dec 1, 2026",30,"4,000",0:00:15,50.0,"30,000",4.0
vidB,How light moves B,"Dec 1, 2026",30,"2,000",0:00:24,80.0,"20,000",0.5
"""


def put(path, text, encoding="utf-8"):
    path.write_text(text, encoding=encoding)
    return path


def test_numbers():
    assert [number(x) for x in ("1,234", "1,234,567.5", "12.5", "12,5", "45%", "0:00:27", "1:05", "1:00:00", "", "--", 7)] == [
        1234, 1234567.5, 12.5, 12.5, 45, 27, 65, 3600, None, None, 7]
    for bad in ("1.2K", "nan", "abc"):
        with pytest.raises(ValueError, match="cannot read"):
            number(bad)


def test_youtube_studio_csv(tmp_path):
    r = summarize([put(tmp_path / "Table data.csv", STUDIO, "utf-8-sig")], variants={"A": "vidA", "B": "moves B"})
    a, b = r["videos"]
    assert (a["id"], a["views"], a["average_view_s"], a["average_viewed"], a["ctr"], b["ctr"], a["duration_s"]) == ("vidA", 4000, 15, 0.5, 0.04, 0.005, 30)
    assert r["totals"]["views"] == 6000 and r["totals"]["average_viewed"] == {"value": 0.6, "videos": 2, "views": 6000}  # weighted, without the sum row
    assert r["totals"]["retention_3s"]["value"] is None and any("retention_3s" in w and "not estimated" in w for w in r["warnings"])  # not invented
    ab = r["ab"]
    assert ab["metrics"]["average_viewed"]["difference"] == 0.3 and ab["metrics"]["average_viewed"]["verdict"] == "NOT_TESTABLE"
    assert ab["metrics"]["retention_3s"]["verdict"] == "NO_DATA" and r["unused_columns"] == {"Table data.csv": ["Video publish time"]}


def test_tiktok_instagram_and_chinese_columns(tmp_path):
    tiktok = put(tmp_path / "t.csv", "Video title\tVideo views\tAverage watch time\tWatched full video\tShares\nclip\t1500\t8.2\t35.5%\t12\n", "utf-16")
    insta = put(tmp_path / "i.csv", "Post ID;Description;Duration (sec);Views;3-second views;Average seconds viewed\n17;reel;20;2000;1300;10\n")
    chinese = put(tmp_path / "c.csv", "內容,影片標題,觀看次數,平均觀看百分比 (%)\n總計,,900,\nv9,光,900,44\n")
    (t,), _ = read_csv(tiktok)
    (i,), _ = read_csv(insta)
    (c,), _ = read_csv(chinese)
    assert (t.views, t.average_view_s, t.completion, t.shares, t.average_viewed) == (1500, 8.2, 0.355, 12, None)
    assert (i.retention_3s, i.average_viewed, i.id) == (0.65, 0.5, "17") and (c.id, c.title, c.average_viewed) == ("v9", "光", 0.44)


def ab(tmp_path, a, b):
    text = f"variant,title,views,3-second retention (%),completion rate (%)\nA,x,{a[0]},{a[1]},{a[2]}\nB,y,{b[0]},{b[1]},{b[2]}\n"
    return summarize([put(tmp_path / "ab.csv", text)])["ab"]


def test_a_b_statistics(tmp_path):
    r = ab(tmp_path, (5000, 60, 20), (5000, 66, 20.5))
    # by hand: p = 0.63, se = sqrt(0.63 * 0.37 * 2 / 5000) = 0.009656, z = 6.21; completion: z = 0.62, p = 0.533
    assert r["metrics"]["retention_3s"]["verdict"] == "DIFFERENT" and r["metrics"]["retention_3s"]["p"] == pytest.approx(5.2e-10, rel=0.1)
    assert r["metrics"]["completion"]["verdict"] == "NO_DIFFERENCE_FOUND" and r["metrics"]["completion"]["p"] == pytest.approx(0.533, abs=0.01)
    assert any("Not a controlled experiment" in w for w in r["warnings"])


def test_a_small_sample_never_has_a_winner(tmp_path):
    r = ab(tmp_path, (200, 10, 5), (180, 90, 80))
    assert {m["verdict"] for m in r["metrics"].values()} == {"INSUFFICIENT_SAMPLE", "NO_DATA"} and all(m["p"] is None for m in r["metrics"].values())
    assert "INSUFFICIENT SAMPLE" in r["warnings"][0]


def test_youtube_analytics_json(tmp_path, capsys):
    def report(name, names, rows):
        return put(tmp_path / name, json.dumps({"kind": "youtubeAnalytics#resultTable", "columnHeaders": [{"name": n} for n in names], "rows": rows}))

    table = report("table.json", ["video", "views", "averageViewDuration", "averageViewPercentage", "likes"],
                   [["vidA", 3000, 14, 46.7, 80], ["vidB", 2500, 20, 0.9, 90]])
    curve = report("vidA.json", ["elapsedVideoTimeRatio", "audienceWatchRatio"], [[0.05, 1.1], [0.15, 0.7], [0.5, 0.4]])
    assert cli.main(["analytics", str(table), str(curve), "--duration", "vidA=30", "--variant", "A=vidA", "--variant", "B=vidB", "--out", str(tmp_path / "輸出")]) == 0
    r = json.loads((tmp_path / "輸出/analytics_summary.json").read_text(encoding="utf-8"))
    a, b = r["videos"]
    assert a["retention_3s"] == pytest.approx(0.9) and a["views"] == 3000 and a["average_viewed"] == 0.467 and b["average_viewed"] == pytest.approx(0.009)  # 3 s of 30 s is 0.1
    assert "do not promise" in r["note"]
    capsys.readouterr()
    assert cli.main(["analytics", str(curve)]) == 1 and "--duration vidA=SECONDS" in capsys.readouterr().err
    assert cli.main(["analytics", str(put(tmp_path / "x.json", "{}"))]) == 1 and "columnHeaders" in capsys.readouterr().err


def test_bad_input_is_named(tmp_path):
    csv = put(tmp_path / "a.csv", STUDIO)
    twice = put(tmp_path / "b.csv", "Content,Views\nvidA,9\n")
    for args, text in ((([csv, twice],), "twice"), (([put(tmp_path / "c.csv", "a,b\n1,2\n")],), "names the video"),
                       (([put(tmp_path / "d.csv", "Content,Views\nv,1.2K\n")],), "line 2")):
        with pytest.raises(ValueError, match=text):
            summarize(*args)
    for variants, text in (({"A": "nothing"}, "no video"), ({"A": "light", "B": "vidB"}, "to A and to B"), ({"C": "vidA"}, "A or B")):
        with pytest.raises(ValueError, match=text):
            summarize([csv], variants=variants)
