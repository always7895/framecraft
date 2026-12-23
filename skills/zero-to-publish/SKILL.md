---
name: zero-to-publish
description: Take a short film from a brief to a checked upload package with framecraft autopilot and framecraft publish. Use when asked for a complete short video, an A/B pair of openings, a platform pre-check, or a post to YouTube Shorts, TikTok, Instagram Reels, X, Bilibili, Xiaohongshu or Douyin.
---

# Brief to upload package

```bash
framecraft autopilot --demo --out out/demo
framecraft autopilot --topic "How rivers bend" --out out/rivers
framecraft autopilot examples/brief.json --out out/orbit
framecraft publish --video out/orbit/film_A.mp4 --platforms all --meta examples/publish_meta.json --out out/orbit/publish
```

## Steps

1. Copy `examples/brief.json`. Give both hooks the same length and change one thing between them.
2. Write picture and cause for each shot. Pick `kind` (fx, scene3d, video); leave `engine` on auto unless you need one.
3. Run without `--submit` first. It plans, checks the budget and renders CPU shots only.
4. WAITING names the missing clip. Run again with `--submit`, or put the clip there by hand, then repeat the same command.
5. FAIL names the gate. Fix the brief or the shot, not the threshold.
6. Watch both films at full size with sound. Read `report_A.png` and `publish/<platform>/post.md`.

## Publishing

- Never add `--approve-publish` on your own. A person who watched the film has to ask for it.
- Never ask for a token in chat and never write one to a file. The person sets the environment variable.
- `unknown` or `already_sent`: look at the account first. Deleting `receipt.json` allows a second post.
- Bilibili, Xiaohongshu and Douyin: hand over the package. Do not automate a login page.
- Set `made_with_ai`, `paid_partnership` and `own_brand` to what is true for this film.

Do not promise views. Post A and B, wait, and read the numbers of the account.
