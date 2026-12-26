---
name: cloud-video-production
description: Judgment & safety rules for ReelForge video production, commercial rights tiers, consent gates, and HOLD sign-off.
---

# Video production (irreducible judgment rules)

Use `reelforge schema brief|timeline|job|words` and `reelforge lint-rules` instead of memorizing fields or thresholds. Plan offline first (`HOLD`); paid renders and publishing require explicit human approval.

```bash
reelforge doctor
reelforge schema brief
reelforge autopilot --demo --out out/demo
```

## Safety, rights & consent boundaries

- Never add `--approve-publish`, `--confirm-rights`, `--force-republish`, `--max-usd > 0`, or `--force-resend` without explicit human sign-off after viewing the finished film.
- Never guess `commercial_use: "allowed"` on stock, custom workflows, voice clones, or third-party assets; keep unverified items `"unknown"`.
- Commercial-safe L1 defaults: `wan_2_2`/`wan_2_1`, `flux_schnell`, `sam2`+`birefnet`, `qwen3_tts` (`voice_design`), `talker_t2av`, `ace_step_1_5`, `diffrhythm_2`, `echomimic`/`infinitetalk`/`liveportrait` (`detector="yunet"`).
- Hard-locked L3 non-commercial (never clear for commercial without Owner `--confirm-rights` + written `Commercial-Override:` + `https://` URL): `matanyone`, `mmaudio`, `omni2sound`, `f5_tts`, `flux_dev`, `insightface`, `suno_free`, `udio_free`.
- Lip-sync and voice cloning ALWAYS require `consent_recorded=True` (commercial and non-commercial alike).
- Keep `--no-local-gpu` / `REELFORGE_DISABLE_LOCAL_GPU=1` honored; never route paid/GPU work to localhost when locked.
- Never ask for tokens in chat, automate login/CAPTCHA walls, or promise views (`FORECAST` is always `UNVERIFIED`).

## Editorial craft & stop rules

- Give every shot one concrete subject, one motion, and a physical `cause`; derive end frames via `image_edit` (`edit_from`), not unrelated prompts.
- Stop immediately on `FlowHalted`, unknown remote send status (never blindly resend), or CAPTCHA/login walls.
- Gate PASS covers only measured checks; watch the finished film with sound and muted before sign-off.
