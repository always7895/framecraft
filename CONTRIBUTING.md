# Contributing

## 繁體中文

1. 從 `main` 開分支，一個 PR 只做一件事。
2. 送出前三項都要過：

   ```bash
   pytest
   ruff check .
   python tools/privacy_scan.py
   ```

3. 新邏輯要附測試。外部工具用假伺服器或假程式測，不要在測試中下載模型或花點數。
4. 新後端：繼承 `framecraft/backends/base.py` 的 `RenderBackend`。`plan()` 不得連網，`validate()` 一次回報所有問題，成品要用 `probe()` 核對幀數。在 `framecraft/backends/registry.py` 登記名稱、幀數規則、幀率與權利；其他地方不寫死引擎名稱。不進本庫的後端、人聲與平台請做成插件，見 `framecraft/plugins.py`。
5. 新規則包：放在 `framecraft/qa/rules/presets/`，每條 error 規則至少一個 block 案例，並保留 pass 案例與已知漏洞。
6. 新 Skill：90 行以內，指令必須能執行。說明做法，不寫口號。
7. 新平台：繼承 `framecraft/publish/base.py` 的 `SocialPublisher`，只用官方 API，附上文件連結、假伺服器測試與「未核准不送出」測試。
8. 示範圖由 `python tools/make_demos.py` 與 `python tools/render_showcase_gifs.py` 產生，不要手改。
9. 不收：繞過服務限制的功能、客戶資料、真人影像、未附來源的成效數字。

提交即表示你同意以 MIT 授權你的貢獻。

## English

1. Branch from `main`. One change per pull request.
2. All three must pass before you open it:

   ```bash
   pytest
   ruff check .
   python tools/privacy_scan.py
   ```

3. New logic comes with a test. Test outside tools with a fake server or program. Tests must not download models or spend credits.
4. New backend: extend `RenderBackend` in `framecraft/backends/base.py`. `plan()` must stay offline, `validate()` reports every problem at once, and the output's frame count is checked with `probe()`. Register its name, frame rule, frame rates and rights in `framecraft/backends/registry.py`; no other file lists engine names. Backends, voices and platforms that live elsewhere are plugins, see `framecraft/plugins.py`.
5. New rule preset: place it in `framecraft/qa/rules/presets/`. Every error rule needs a block case; keep pass cases and known gaps.
6. New skill: at most 90 lines, with commands that run. Describe the method, no slogans.
7. New platform: extend `SocialPublisher` in `framecraft/publish/base.py`. Official API only, with a link to its document, a fake-server test and a test that nothing is sent without approval.
8. Demo pictures come from `python tools/make_demos.py` and `python tools/render_showcase_gifs.py`. Do not edit them by hand.
9. Not accepted: features that bypass service limits, client data, footage of real people, performance figures without a source.

By contributing you agree to license your work under MIT.
