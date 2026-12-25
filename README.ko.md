[English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | **한국어** | [Español](README.es.md)

# ReelForge

크로스 하드웨어 AI 영상 제작 및 자동 편집 엔진. 기획서(brief)부터 품질 하드 게이트 검증을 통과한 업로드 패키지까지 한 번에 제작합니다. 아래 세 데모 영상은 모두 오프라인 CPU만으로 렌더링되어 모든 게이트를 통과했습니다:

| 데이터 그래픽 | 키네틱 자막 | 토크 클립 |
|---|---|---|
| ![빛의 네트워크 위 숫자 144](docs/assets/hero_data_shock.gif) | ![외곽선 단어 팝업과 이중 언어 자막](docs/assets/hero_tech_kinetic.gif) | ![음성에 맞춰 강조되는 이중 언어 자막](docs/assets/hero_podcast_clip.gif) |
| [리포트](docs/assets/hero_data_shock.report.json) | [리포트](docs/assets/hero_tech_kinetic.report.json) | [리포트](docs/assets/hero_podcast_clip.report.json), 합성 음성, [CC0](examples/templates/podcast_clip/README.md) |

```bash
reelforge autopilot examples/templates/data_shock/brief.json --out out/data_shock
reelforge autopilot examples/templates/tech_kinetic/brief.json --out out/tech_kinetic
reelforge autopilot examples/templates/podcast_clip/brief.json --out out/podcast_clip
```

![동일한 클립에서 게이트 해제 시와 ReelForge 적용 시 비교](docs/assets/gates_off_vs_on.png)

## 설치

GitHub 태그 릴리스에서 `reelforge`를 바로 설치합니다(Python 3.11+ 및 `git` 필요):

```bash
pip install "reelforge @ git+https://github.com/always7895/reelforge.git@v3.0.0"
pip install "reelforge[ffmpeg] @ git+https://github.com/always7895/reelforge.git@v3.0.0"
reelforge doctor
reelforge autopilot --demo --out out/demo
```

ReelForge v3.0.0(구 FrameCraft)은 충돌 없는 `reelforge` 패키지명과 CLI를 사용하며, 기존 `~/.framecraft` 영수증/원장을 자동 마이그레이션하고 기존 `FRAMECRAFT_*` 환경 변수도 하위 호환으로 지원합니다. 모든 산출물은 기본적으로 `HOLD` 상태로 유지되며 `--approve-publish` 없이는 게시되지 않습니다. 조회수는 보장하지 않으며 모든 예측 필드는 `UNVERIFIED`로 표기됩니다.

![기획부터 업로드 패키지까지 8단계 파이프라인 아키텍처](docs/demos/demo_pipeline_architecture.png)

## v3.0.0 주요 업그레이드

### 1. 동적 로컬 VRAM 핸드오프 (ComfyUI + 로컬 LLM + Blender)
- 단일 GPU 환경에서 ComfyUI와 로컬 GPU LLM, Diffusers, Blender 사이를 전환할 때 유휴 ComfyUI에 `POST /free`를 보내 모델을 언로드하고 `nvidia-smi`로 해제를 검증합니다.
- `--no-local-gpu`, `REELFORGE_DISABLE_LOCAL_GPU=1`, `CUDA_VISIBLE_DEVICES`를 엄격히 준수하며 실행 중인 큐는 중단하지 않습니다.

### 2. 오픈소스 핵심 기법을 통합한 5대 자동 편집 엔진 (100% 오프라인 CPU)
- **내장 MIT YuNet ONNX + 능동 화자 리프레임**: OpenCV 4/5 모두 지원(메모리 버퍼 로드로 한글 경로 호환). 해석적 임계 감쇠 스프링 추적, 입 영역 ROI 능동 화자 감지, 2인 화자 자동 분할 화면(`reelforge reframe --layout single|auto|split`) 제공.
- **음성 대역 적응형 무음 제거**: 300–3400 Hz 채널별 FFT 이중봉 노이즈 플로어 추정(`[-50, -28] dBFS` 클램프), 비대칭 80/120 ms 패딩 및 선택적 로컬 Silero-VAD ONNX(`--vad silero`) 지원.
- **3단계 단어 비분할 하이라이트 추출**: 단어 중간 절단을 원천 차단하며, `--llm` 옵션으로 로컬 LLM을 독립 2단계 점수화기로 연결할 수 있습니다.
- **스트리밍 HSV+Luma 컷 감지 및 동작 피크 비트 정렬**: 50 MB 미만 메모리로 단일 프레임 플래시를 제거하고, 다운비트/드롭을 검출하여 트랜지션 핸들과 동일 소스 비중복을 유지한 채 컷 내부 동작 피크를 비트에 맞춥니다(`align_peaks_to_beats`).
- **0프레임 립싱크 유지 타임라인 B-Roll**: `reelforge broll`은 원본 오디오를 자르지 않고 `resumed_trim`을 삽입 프레임 수만큼 정확히 보정해 립싱크를 유지합니다.

### 3. 크로스 하드웨어 자동 설정, 3줄 Python SDK, AI Harness 연동

```bash
reelforge init --out ~/.reelforge/profile.json
reelforge harness setup --root ./out --targets claude,codex,cursor,antigravity,pi
reelforge studio --root out
```

```python
from reelforge import Studio

studio = Studio.auto("out")
report = studio.autocut("talk.mp4", count=3, seconds=30, vertical=True, layout="auto")
```

- `reelforge init`: CPU 전용, Apple Silicon, 단일/다중 GPU 및 클라우드 구성을 자동 감지합니다.
- `reelforge harness setup`: 기본 dry-run(`--apply` 시 적용), 샌드박스 `--root` 강제, `0o600` 원자적 백업으로 Claude Code, Codex, Cursor, Antigravity, Pi를 안전하게 구성합니다.
- 로컬 Studio Web UI(`127.0.0.1` 전용)에 `/api/vram`, `/api/autocut`, `/api/workflows` 엔드포인트를 추가했습니다.

## 지원 백엔드 및 6개 플랫폼 배포 패키지

| 분류 | 백엔드 | 특징 |
|---|---|---|
| 클라우드 | Flow, Colab, fal.ai, SwarmUI, HttpJob, ComfyUI Remote | 단일 `JobSpec`, `--max-usd` 예산 잠금, 원장 기반 중복 과금 방지 |
| 로컬 GPU | ComfyUI Local, Custom Workflow, Diffusers, Blender GPU, Local LLM | 동적 VRAM 해제 및 `--no-local-gpu` 하드 격리 |
| 로컬 CPU | Procedural, Three.js / GLSL, Manim, ScreenComposer | GPU 없이 오프라인 프레임 결정론 렌더링 |

![단일 영상에 대한 6개 플랫폼 사전 점검 매트릭스](docs/demos/demo_publish_matrix.png)

상세 가이드와 검증 결과는 [README.md](README.md) 및 [docs/TESTED.md](docs/TESTED.md)를 참고하세요.

## 라이선스

MIT. 서드파티 고지사항은 [NOTICE.md](NOTICE.md), 변경 내역은 [CHANGELOG.md](CHANGELOG.md)를 확인하세요.
