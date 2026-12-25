---
name: cloud-video-production
description: End-to-end FrameCraft video production, backend selection, audio mastering/realism gates, NLE export, and safety rules for publishing, rights, and paid renders.
---

# Video production (judgment rules + core entrypoints)

Run `framecraft schema brief` (or `timeline`, `job`, `words`) instead of guessing JSON field names. Plan first (`plan` is offline and free); `submit` spends time or credits and requires human approval.

```bash
framecraft doctor
framecraft schema brief
framecraft autopilot --demo --out out/demo
framecraft autopilot examples/brief.json --ab --out out/orbit
framecraft lint-rules --brief examples/brief.json
framecraft rhythm out/orbit/film_A.mp4 --timeline out/orbit/film_A.timeline.json
framecraft audio-realism --stem foley.wav --material soft_organic --bgm bed.wav
framecraft vqa out/orbit/film_A.mp4 --timeline out/orbit/film_A.timeline.json --json
framecraft export out/orbit/film_A.timeline.json --out for-editor --to otio,fcpxml,opencut,remotion
framecraft publish --video out/orbit/film_A.mp4 --platforms all --meta examples/publish_meta.json --out out/orbit/publish
```

## Irreducible safety & rights rules

- Never add `--approve-publish`, `--confirm-rights`, `--force-republish`, `--accept-usd`, or `--force-resend` without explicit human sign-off after viewing the finished film.
- Never guess `commercial_use: "allowed"` on stock, custom workflows, voice clones, or third-party assets; ask the human and keep unverified assets `"unknown"`.
- Never ask for API tokens in chat or write them to files; the human sets environment variables.
- For Bilibili, Xiaohongshu, and Douyin, hand over the export package; never automate login pages or bypass CAPTCHA/limits.
- Set `made_with_ai`, `paid_partnership`, and `own_brand` truthfully. Never promise or forecast views.

## Shot, audio & stop rules

- Each shot needs one visual subject, one motion, and its physical cause (`cause`). Avoid quality filler (`8K`, `masterpiece`); `framecraft lint-rules` checks this mechanically.
- Keyframes: derive end frames by editing the locked start frame (`image_edit` with `edit_from`), never a fresh unrelated prompt.
- Video engine math: `wan` (`4n+1` frames, size multiple of 16), `ltx` (`8n+1`, multiple of 32), `cogvideox` (`4n+1`, start frame only).
- Audio targets: `-16` to `-13` LUFS, true peak `<= -1.0` dBTP, mono loss `<= 4.5` LU, voice ducking `8` to `15` dB, `80 Hz` HPF on non-bass stems, soft organic Foley (foliage/husk/paper) `<= -26` dBFS RMS (never plastic wrapper proxies; checked by `framecraft audio-realism`).
- Stop immediately on `FlowHalted`, unknown send status (never blindly resend the same job id), login/CAPTCHA walls, or unreviewed voice/ASR downloads (`--yes` requires consent).
- A gate PASS covers only what is measured. Watch the finished film at 100% with sound and once muted before signing off.
