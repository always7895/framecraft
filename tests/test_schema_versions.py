"""Files of v1.0.1 stay readable, and files of a newer FrameCraft are refused."""
import json

import pytest
from pydantic import BaseModel, ValidationError

from framecraft.audio.voiceover import Captions, Segment, Voiceover
from framecraft.backends.base import JobSpec, Quiet, SourceRef
from framecraft.media import sha256_file
from framecraft.pipeline.autopilot import DEMO, Brief, BriefShot, cache_key
from framecraft.pipeline.report import Report
from framecraft.post.grade import Look
from framecraft.post.master_assembler import Card, Cut, Timeline
from framecraft.post.transitions import Transition
from framecraft.publish.receipts import Book
from framecraft.schema.provenance import Asset, Provenance

# written by Timeline.model_dump_json() and JobSpec.model_dump_json() of v1.0.1
OLD_TIMELINE = """{"width":360,"height":640,"fps":24,"total_frames":20,"cuts":[{"id":"a","first":0,"last":19,"source":"a.mp4","trim":3,"sha256":null}],
"cards":[{"text":"x","first":1,"last":9,"position":"top","size":0.06,"color":"#FFFFFF"}],"safe_area":{"top":0.12,"bottom":0.2,"left":0.08,"right":0.12},"audio":"mix.wav"}"""
OLD_JOB = """{"id":"waves-01","project":"demo","kind":"video","prompt":"Waves","negative_prompt":"","frames":null,"edit_from":null,"edit_from_sha256":null,"width":480,"height":832,
"fps":16,"num_frames":81,"seed":0,"params":{"engine":"wan","offload":"model"}}"""


def test_v1_0_1_files_are_readable():
    t = Timeline.model_validate_json(OLD_TIMELINE)
    assert (t.schema_version, t.cuts[0].camera, t.audio_loop, t.cards[0].backing, t.sync_evidence) == (1, "moving", False, "box", "measured")
    assert JobSpec.model_validate_json(OLD_JOB).num_frames == 81
    old = json.loads(OLD_JOB)
    assert json.loads(JobSpec.model_validate_json(OLD_JOB).model_dump_json()) == old  # and v1.0.1 can read ours


@pytest.mark.parametrize("cls, data", [
    (Timeline, json.loads(OLD_TIMELINE)), (Brief, json.loads(DEMO.read_bytes())), (Provenance, {}), (Book, {}),
    (Report, {"brief": "b", "status": "HOLD", "variants": "A", "took_s": 1, "stages": [], "forecast": {}})])
def test_a_newer_schema_is_refused_by_name(cls, data):
    assert cls.model_validate(data).model_dump()["schema_version"] == cls.SUPPORTED == 1
    with pytest.raises(ValidationError, match=f"schema_version 2 of this {cls.__name__} is newer than 1"):
        cls.model_validate({**data, "schema_version": 2, "a_field_of_the_future": 1})
    with pytest.raises(ValidationError):
        cls.model_validate({**data, "schema_version": 0})


def test_source_ref_takes_a_path_or_a_record(tmp_path):
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x")
    assert SourceRef.model_validate(str(f)) == SourceRef(path=f) and SourceRef(path=f, sha256=sha256_file(f)).errors() == []
    assert SourceRef(path=f, sha256="0" * 64).errors() == ["hash mismatch a.mp4"] and SourceRef(path=tmp_path / "b").errors() == ["missing b"]


def test_provenance_is_checked_and_follows_parents():
    def asset(i, use="allowed", role="clip", parents=()):
        return {"asset_id": i, "sha256": i[0] * 64, "role": role, "origin": "provided", "commercial_use": use, "parents": parents}

    p = Provenance(assets=[
        asset("a-key", "forbidden", "keyframe"), asset("b-clip", parents=["a-key"]), asset("c-other", "unknown"), asset("f-film", role="film", parents=["b-clip"])])
    assert p.problems("f" * 64) == ["a-key: commercial use forbidden"]  # c-other is in another film
    assert p.problems("0" * 64) == ["this film is not listed in provenance.json"]
    for bad in ([asset("a"), asset("a")], [asset("a", parents=["b"])], [{**asset("a"), "commercial_use": "maybe"}]):
        with pytest.raises(ValidationError):
            Provenance(assets=bad)


# the fields of v1.3.0, whose models refuse anything else
V1_3 = {k: set(v.split()) for k, v in {
    "Brief": "assets audio audio_loop budget_credits fps height hooks id intended_use meta platforms scene schema_version seed shots suite voiceover width",
    "Meta": "chapters cover_s description language localizations made_for_kids made_with_ai mode overrides own_brand paid_partnership postiz privacy tags title",
    "LocalText": "description tags title",
    "Chapter": "at_s text",
    "PostizTarget": "channels schedule_at",
    "PostizChannel": "id settings type",
    "BriefShot": "camera card card_motion card_position card_style cause end engine enter estimate_s id job kind params picture seconds source start stock_query",
    "SourceRef": "asset_id in_s path sha256",
    "Rights": "asset_id attribution commercial_use creator license_id license_url source_url",
    "Voiceover": "align asr_model captions ducking segments",
    "Segment": "audio_path end_s id provider shot_id speed start_s text voice",
    "Ducking": "attack_ms bed_db ratio release_ms threshold_db",
    "Captions": "backing color highlight_color position size",
    "Timeline": "audio audio_loop cards cuts fps height safe_area schema_version sync_evidence total_frames width",
    "Cut": "camera enter first id last sha256 source trim",
    "Card": "backing color first highlight_color last mode motion motion_frames position size text words",
    "SafeArea": "bottom left right top",
    "Provenance": "assets brief_id intended_use schema_version",
    "Asset": "asset_id attribution caveat commercial_use creator license_id license_url model origin parents provider retrieved_at role sha256 source_url workflow_sha256",
    "JobSpec": "edit_from edit_from_sha256 fps frames height id kind negative_prompt num_frames params project prompt seed width",
    "StartEndFrameSpec": "end end_sha256 start start_sha256",
}.items()}


def unknown_to_v1_3(m) -> set[str]:
    """Fields that a model writes and v1.3.0 would refuse."""
    out, written = set(), m.model_dump(mode="json")
    if type(m).__name__ in V1_3:
        out |= {f"{type(m).__name__}.{k}" for k in set(written) - V1_3[type(m).__name__]}
    for v in (getattr(m, k) for k in type(m).model_fields):
        for x in v if isinstance(v, tuple) else (v,):
            out |= unknown_to_v1_3(x) if isinstance(x, BaseModel) else set()
    return out


def test_files_without_the_new_fields_can_be_read_by_v1_3():
    voice = {"segments": [{"id": "a", "shot_id": "hook-a", "text": "x", "provider": "silent"}]}
    b = Brief.model_validate(json.loads(DEMO.read_bytes()) | {"voiceover": voice})
    asset = {"asset_id": "a", "sha256": "a" * 64, "role": "clip", "origin": "provided", "caveat": "kept"}
    t = Timeline.model_validate(json.loads(OLD_TIMELINE))
    karaoke = Card(mode="karaoke", words="w.json", first=0, last=3)
    p = Provenance(assets=[asset])
    for m in (b, t, p, karaoke, JobSpec.model_validate_json(OLD_JOB)):
        assert unknown_to_v1_3(m) == set()
        assert type(m).model_validate_json(m.model_dump_json()) == m
    assert p.model_dump()["assets"][0]["caveat"] == "kept"
    # and a field that is used is written, so v1.3 refuses the file instead of ignoring it
    new = t.model_copy(update={"look": Look(grain=1), "cuts": (t.cuts[0].model_copy(update={"transition": Transition(kind="zoom")}),)})
    loud = Card(preset="bold_pop", mode="karaoke", words="w.json", first=0, last=3, second_line="y")
    assert unknown_to_v1_3(new) == {"Timeline.look", "Cut.transition"} and unknown_to_v1_3(loud) == {"Card.word_motion", "Card.second_line"}
    assert Provenance(assets=[asset | {"motion_evidence": "synthetic"}]).model_dump()["assets"][0]["motion_evidence"] == "synthetic"


@pytest.mark.parametrize("cls", [JobSpec, Cut, Card, Timeline, Brief, BriefShot, Voiceover, Captions, Segment, Asset])
def test_new_fields_have_a_plain_default(cls):
    """Quiet compares with .default, which default_factory leaves undefined."""
    assert issubclass(cls, Quiet) and cls.NEW <= set(cls.model_fields)
    assert all(cls.model_fields[k].default_factory is None and not cls.model_fields[k].is_required() for k in cls.NEW)


def test_cache_keys_of_v1_3_are_unchanged():
    jobs = (JobSpec(id="a", project="p", kind="fx", params={"effect": "nebula"}),
            JobSpec(id="b-2", project="p", kind="video", prompt="海浪", width=480, height=832, fps=16, num_frames=81, seed=7,
                    params={"engine": "wan", "rights": {"license_id": "x"}}))
    assert [cache_key("procedural", j, w) for j, w in zip(jobs, (None, {"n": 1}))] == [
        "ab53146feccefead17c24ff57e30d076aa4aa60ea0b7bd5218dd2bfd4c4dabb3", "ea067a65d55b5d83810ac6479507524f3aea36741edd6fb2996586e294113d5b"]
