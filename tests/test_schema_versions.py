"""Files of v1.0.1 stay readable, and files of a newer FrameCraft are refused."""
import json

import pytest
from pydantic import ValidationError

from framecraft.backends.base import JobSpec, SourceRef
from framecraft.media import sha256_file
from framecraft.pipeline.autopilot import DEMO, Brief
from framecraft.pipeline.report import Report
from framecraft.post.master_assembler import Timeline
from framecraft.publish.receipts import Book
from framecraft.schema.provenance import Provenance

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
