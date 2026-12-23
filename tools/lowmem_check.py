"""Make a 60 s film at 1080x1920 the way a small machine would, and fail when a rule of the low memory profile is broken.

  docker run --rm --memory=3g --memory-swap=3g -v "$PWD:/work" --entrypoint python IMAGE tools/lowmem_check.py --out DIR --profile auto --cgroup

Two films (A and B) with cards, karaoke captions and both gates from a brief, then one film with a single card that stands for all 60 seconds.
--cgroup also demands a cgroup v2 limit, no OOM kill, and prints the peak. A second run with the same --out keeps the shots, not the films.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from framecraft.media import probe

CGROUP = Path("/sys/fs/cgroup")
TEXT = ("光線穿過水面時會彎曲，方向在一瞬間改變。水波把光聚成一條一條的亮線，在池底慢慢移動。空氣中的微粒讓光散開，所以我們看得見光的路徑。"
        "每一條光帶都跟著自己的波前進，彼此交錯卻不會互相干擾。當兩個點靠得夠近，它們之間就會連成一條線，離開之後又各自安靜下來。"
        "This film was drawn by code, frame by frame, on a small computer with very little memory.")


def brief() -> dict:
    def shot(effect, seconds, card, **kw):
        return {"picture": effect, "cause": "Drawn by code", "seconds": seconds, "params": {"effect": effect, "speed": 1.6}, "card": card, "card_position": "top", **kw}

    return {"id": "lowmem", "meta": {"title": "Sixty seconds", "made_with_ai": False}, "seed": 20,
            "hooks": [shot("nebula", 2, "六十秒的光"), shot("nebula", 2, "光會轉彎嗎？")],
            "shots": [shot("caustics", 17, "水把光彎過去", enter="punch"), shot("ribbons", 23, "空氣把光散開", enter="dip"), shot("network", 18, "靠近就連成線", enter="punch")],
            "voiceover": {"segments": [{"id": "all", "start_s": 0.25, "end_s": 59.75, "text": TEXT, "provider": "silent"}]}}


def framecraft(*args: str) -> str:
    at = time.monotonic()
    p = subprocess.run([sys.executable, "-m", "framecraft", *args], stdout=subprocess.PIPE, encoding="utf-8")
    print(p.stdout if args[0] == "autopilot" else "", f"{args[0]} took {time.monotonic() - at:.0f} s, exit code {p.returncode}", flush=True)
    if p.returncode:
        raise SystemExit(f"framecraft {' '.join(args)} failed: {p.stdout[-3000:]}")
    return p.stdout


def events() -> dict[str, int]:
    return {k: int(v) for k, v in (x.split() for x in (CGROUP / "memory.events").read_text().splitlines())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--profile", choices=("auto", "low"), required=True)
    ap.add_argument("--cgroup", action="store_true", help="demand a cgroup v2 limit and read what it counted")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    chosen = ["--memory-profile", a.profile] if a.profile != "auto" else []  # auto has to work without being asked for
    if a.cgroup:
        print("memory.max", (CGROUP / "memory.max").read_text().strip())
    memory = next(r["detail"] for r in json.loads(framecraft("doctor", "--json", *chosen))["checks"] if r["check"] == "memory")
    print("doctor:", memory)
    if "profile low" not in memory or a.cgroup and "limited by the container" not in memory:
        raise SystemExit("the low profile was not chosen, or the limit of the container was not seen")

    path = a.out / "brief-60s.json"
    path.write_text(json.dumps(brief(), ensure_ascii=False), encoding="utf-8")
    if "memory profile low" not in framecraft("autopilot", str(path), "--ab", "--out", str(a.out / "film"), *chosen):
        raise SystemExit("autopilot did not run in the low profile")
    films = json.loads((a.out / "film/report.json").read_text(encoding="utf-8"))["stages"][7]["films"]
    for v in "AB":
        if any(films[v][gate]["verdict"] != "PASS" for gate in ("technical", "structure")) or "karaoke_highlight" not in films[v]["structure"]["contrast"]:
            raise SystemExit(f"a gate of film {v} did not run or did not pass")

    timeline = json.loads((a.out / "film/film_A.timeline.json").read_text(encoding="utf-8"))
    timeline["cards"] = [{"text": "六十秒\n同一張字卡", "first": 0, "last": 1439, "position": "top", "backing": "clean_shadow"},
                         {"mode": "karaoke", "words": str(a.out / "film/words_A.json"), "first": 0, "last": 1439, "backing": "edge_band"}]
    (a.out / "card.timeline.json").write_text(json.dumps(timeline), encoding="utf-8")
    made = json.loads(framecraft("assemble", str(a.out / "card.timeline.json"), "--out", str(a.out / "card.mp4"), *chosen))
    print("one card for 60 s:", made["cards"][0], "captions:", made["cards"][1]["captions"])
    framecraft("structure", str(a.out / "card.mp4"), "--timeline", str(a.out / "card.timeline.json"))
    for f in (a.out / "film/film_A.mp4", a.out / "film/film_B.mp4", a.out / "card.mp4"):
        info = probe(f)
        if (info["width"], info["height"], info["frames"]) != (1080, 1920, 1440):
            raise SystemExit(f"{f.name} is {info['width']}x{info['height']} with {info['frames']} frames")
    if a.cgroup:
        peak = CGROUP / "memory.peak"
        print("memory.peak", f"{int(peak.read_text()) / 1024**3:.2f} GiB, page cache included" if peak.exists() else "is not offered by this kernel")
        print("memory.events", events())
        if events()["oom_kill"]:
            raise SystemExit("the kernel killed a process for lack of memory")
    print("OK: three films at 1080x1920, 1440 frames each")
    return 0


if __name__ == "__main__":
    sys.exit(main())
