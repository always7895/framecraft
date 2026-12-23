import copy

import pytest
import yaml
from pydantic import ValidationError

from framecraft.qa import declarative_eval as ev
from framecraft.schema.drama_bible import SeriesBible, check_series

SERIES = {
    "title": "巷口的杯子", "characters": [{"id": "C1", "name": "小晴", "look": "short black hair, grey linen shirt"}],
    "products": [{"id": "cup", "name": "霧面陶杯", "approved_text": ["霧面陶杯"]}], "scenes": {"kitchen": "wooden table, window on the left"},
    "episodes": [{"id": "E1", "title": "早晨", "total_frames": 192, "shots": [
        {"id": "S1", "first": 0, "last": 71, "backend": "flow", "scene": "kitchen", "picture": "Steam curls up from a cup", "cause": "hot water meets cool air"},
        {"id": "S2", "first": 72, "last": 131, "backend": "flow", "scene": "kitchen", "picture": "She turns to the window", "cause": "a bird lands outside",
         "characters": ["C1"], "dialogue": [{"character": "C1", "text": "今天會放晴吧"}]},
        {"id": "S3", "first": 132, "last": 191, "backend": "threejs", "scene": "kitchen", "picture": "The cup turns", "cause": "turntable",
         "product": "cup", "card": "霧面陶杯"}]}]}


def edited(fn):
    d = copy.deepcopy(SERIES)
    fn(d["episodes"][0], d)
    return d


def test_valid_series_and_prompt():
    s = SeriesBible(**SERIES)
    assert check_series(s, ev.load_suite()) == []
    p = s.prompt("E1", "S2")
    assert "grey linen shirt" in p and "window on the left" in p and "bird lands" in p


@pytest.mark.parametrize("fn, msg", [
    (lambda e, d: e["shots"][1].update(first=73), "expected 72"),
    (lambda e, d: e["shots"][1].update(first=71), "expected 72"),
    (lambda e, d: e.update(total_frames=193), "declares 193"),
    (lambda e, d: e["shots"][2].update(id="S1"), "duplicate shot"),
    (lambda e, d: e["shots"][0].update(cause=""), "at least 1"),
    (lambda e, d: e["shots"][0].update(scene="roof"), "unknown scene"),
    (lambda e, d: e["shots"][0].update(characters=["C9"]), "unknown characters"),
    (lambda e, d: e["shots"][2].update(product="mug"), "unknown product"),
    (lambda e, d: e["shots"][1].update(characters=[]), "on-screen speakers"),
    (lambda e, d: d["episodes"].append(e), "duplicate episode"),
    (lambda e, d: e.update(mood="x"), "Extra inputs"),
    (lambda e, d: e["shots"][0].update(backend="magic"), "unknown engine magic"),
])
def test_structure_errors(fn, msg):
    with pytest.raises(ValidationError, match=msg):
        SeriesBible(**edited(fn))


def test_pluggable_limits_and_copy_rules(tmp_path):
    f = tmp_path / "品牌.yaml"
    f.write_text(yaml.safe_dump({"limits": {"min_shot_frames": 61, "frame_grid": 24, "max_product_share": 0.2, "first_product_by_s": 2},
                                 "rules": [{"id": "NO_WEATHER", "type": "forbid_regex", "value": "放晴"}]}), encoding="utf-8")
    d = edited(lambda e, _: e["shots"][2].update(card="最棒的杯子"))
    got = {x.rule for x in check_series(SeriesBible(**d), ev.load_suite(f))}
    assert got == {"MIN_SHOT", "FRAME_GRID", "PRODUCT_SHARE", "FIRST_PRODUCT", "NO_WEATHER", "CARD_TEXT"}


# ---------- declarative evaluation ----------
def test_default_suite_blocks_every_attack():
    r = ev.run(ev.load_suite())
    assert r["counts"]["FAIL"] == 0, [x for x in r["rows"] if x["status"] == "FAIL"]
    assert r["counts"]["PASS"] >= 40 and r["counts"]["KNOWN_GAP"] >= 1


@pytest.mark.parametrize("bad", [
    {"rules": []}, {"rules": [{"id": "A", "type": "forbid", "value": "x"}]}, {"rules": [{"id": "A", "type": "forbid_regex", "value": "("}]},
    {"rules": [{"id": "A", "type": "forbid_regex", "value": "x*"}]}, {"rules": [{"id": "A", "type": "max_length", "value": "9"}]},
    {"rules": [{"id": "A", "type": "forbid_regex", "value": "x", "vaule": 1}]}, {"rules": [{"id": "A", "type": "forbid_regex", "value": "x"}] * 2},
    {"rules": [{"id": "A", "type": "forbid_regex", "value": "x"}], "mutations": ["nope"]},
    {"rules": [{"id": "A", "type": "forbid_regex", "value": "x"}], "cases": [{"id": "c", "text": "x", "expect": "block", "rule": "B"}]},
])
def test_broken_suite_is_refused(tmp_path, bad):
    f = tmp_path / "s.yaml"
    f.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises((ValidationError, Exception)) as e:
        ev.load_suite(f)
    assert type(e.value).__name__ in ("ValidationError", "PatternError", "error")


def test_rule_types_and_exit_codes(capsys, tmp_path):
    s = ev.Suite(rules=[{"id": "NAME", "type": "require_regex", "value": "陶杯"}, {"id": "LEN", "type": "max_length", "value": 5}])
    assert set(s.findings("一二三四五六")) == {"NAME", "LEN"} and s.findings("陶 杯") == {}
    assert ev.main(["--text", "保證獲利"]) == 1 and ev.main(["--text", "陶瓷杯"]) == 0
    assert ev.main(["--text", "最後3組"]) == 0 and "FALSE_URGENCY" in capsys.readouterr().out  # a warning is shown but does not fail
    assert ev.main([]) == 0
    f = tmp_path / "s.yaml"
    f.write_text(yaml.safe_dump({"rules": [{"id": "A", "type": "forbid_regex", "value": "x"}], "cases": [{"id": "c", "text": "y", "expect": "block"}]}), encoding="utf-8")
    assert ev.main([str(f)]) == 1
