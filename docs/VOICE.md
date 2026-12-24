# 內建旁白與轉逐字稿

兩個指令都在本機以 CPU 執行，不上傳任何內容，也不需要帳號。

## 旁白：`framecraft voice`

```bash
framecraft voice install --yes
framecraft voice say "今天天氣很好，我們出門走走。" --out hello.wav
```

- `install` 會先列出來源、大小與每個元件的授權，同意後才下載。模型 523 MB，連同獨立的 Python 環境約 650 MB。檔案釘死版本與 SHA-256，不符就刪除並停止；下載中斷可重跑續傳。需要 onnxruntime 有提供輪檔的平台：Windows、Linux、Apple 晶片的 macOS 14 以上，Python 3.11 到 3.14。其中只有 Windows 實測過。
- 安裝後，企劃的旁白段落不寫 `provider` 和 `voice` 就會用它。你自己的錄音、`FRAMECRAFT_TTS_COMMAND` 與 kokoro 設定仍優先。
- 同一輪不論幾段，模型只載入一次；全部唸完就關閉並釋放記憶體。
- 支援華語（可夾英文）與英文。其他文字會明確報錯。模型未安裝、程式中斷或沒有聲音時也一律報錯，不會輸出靜音。
- 阿拉伯數字會先轉成中文讀法。多音字沒有額外處理，偶爾會讀錯，請聽過再發布。
- 音色：`female_tw`（預設）、`female_zh`、`male_zh`。都是合成的聲音，不是任何人的錄音；FrameCraft 不提供聲音複製。
- `framecraft voice remove` 刪除安裝時寫入的全部檔案。

### 預設音色怎麼選的

由量測決定，沒有人工試聽。兩項都過才可當預設，門檻在評分前就寫死：

1. 台灣華語語音辨識（Breeze-ASR-25）的字錯率不超過 10%。
2. 口音分類器判定的台灣口音機率，20 句平均至少 0.80，且至少八成句子過半。

分類器以 Common Voice zh-TW 25 與 zh-CN 22（CC0-1.0）訓練，共 2,067 段，特徵取自 `TencentGameMate/chinese-hubert-base`（模型卡標 MIT，上游沒有授權檔）。測試用的說話者從未在訓練中出現：

| | 段數 | 說話者 | 準確率 | AUC |
|---|---|---|---|---|
| 驗證集 | 441 | 356 | 92.5% | 0.972 |
| 測試集 | 432 | 354 | 90.3% | 0.959 |

候選結果。「第二分類器」是獨立覆核用的 [Accent Detective](https://huggingface.co/JacobLinCool/accent-detective)（MIT），不列入門檻：

| 候選 | 字錯率 | 台灣口音機率 | 過半句數 | 第二分類器 | 通過 |
|---|---|---|---|---|---|
| **BreezyVoice `female_tw`** | 1.4% | 0.925 | 100% | 0.958 | 是 |
| 同上，另外 20 句 | 1.6% | 0.911 | 100% | 0.952 | 是 |
| BreezyVoice `female_zh` | 1.9% | 0.670 | 70% | 0.812 | 否 |
| BreezyVoice `male_zh` | 2.2% | 0.270 | 10% | 0.699 | 否 |
| Kokoro v1.1 中文，9 個音色 | 0.0% 到 3.5% | 0.026 到 0.336 | 0% 到 15% | 0.039 到 0.494 | 否 |
| MeloTTS 中文 | 6.0% | 0.142 | 0% | 0.160 | 否 |

大陸口音的 Kokoro 字錯率和台灣口音一樣低，所以只看語音辨識判斷不出口音。

`female_tw` 的由來：模型原附的兩個音色都沒過。我們讓合成音色 `female_zh` 自己唸句子，挑最像台灣口音的一段當新的提示音，重複兩次；第一次的成品 0.732，沒過。再把語言模型的說話者向量，朝「約 300 位台灣語者平均減約 300 位大陸語者平均」的方向移動。平均值不對應任何一個人，也沒有保留任何錄音。挑選只用另外的 8 句與 12 句，上表的 40 句沒有參與挑選；其中前 20 句曾用來驗收第一次的失敗品。步驟見 `tools/voice_make.py`，評分見 `tools/voice_accent.py`。

已檢查：把樣本加上窄頻與雜訊後，`female_tw` 仍為 0.913；說話者向量往反方向移動則降到 0.412。

限制：

- 分類器約十段錯一段，機率不是人耳判定。沒有人試聽過，請自行抽查。
- 分類器與說話者向量用了同一批語料，第二分類器的訓練資料也含 Common Voice，因此三者並非完全獨立。
- 沒有評估 MOSS-TTS-Nano：它的內建音色取自真人與名人，聲音權利不明。

樣本與完整數字：[female_tw](voice/female_tw.ogg)、[female_tw 另外 20 句](voice/female_tw_new_sentences.ogg)、[female_zh](voice/female_zh.ogg)、[male_zh](voice/male_zh.ogg)、[evaluation.json](voice/evaluation.json)。Kokoro 與 MeloTTS 只留數字，不附樣本。各模型的來源與授權見 [NOTICE.md](../NOTICE.md)。

## 轉逐字稿：`framecraft transcribe`

```bash
pip install faster-whisper
framecraft transcribe talk.mp4 --out talk --language zh --model breeze-asr-25 --yes
framecraft clip talk.mp4 --words talk/words.json --out clips
```

- 輸出 `words.json` 與 `words.srt`，前者可直接給 `clip`、`trim-silence` 與 `assemble --words`。
- `words.json` 標示 `"text_source": "recognized"`：這是機器聽到的內容，發布前請校對。v1.5.0 以前的版本不讀這種檔案；一般旁白的檔案格式不變。
- 資料夾已有 `words.json` 或 `words.srt` 時會拒絕執行，不覆寫你校對過的內容；請換一個資料夾。
- 靜音或沒有人聲的檔案會報錯，不寫任何檔案。
- 模型：`small`（Whisper small，MIT，486 MB）、`breeze-asr-25`（Apache-2.0，1.6 GB，第三方轉檔），或你自己的 CTranslate2 模型資料夾。具名模型釘死版本，同意後才下載。`breeze-asr-25` 通常不加標點，字幕只依長度與停頓分行。

實測錯誤率（中文算字，英文算詞，未計標點與大小寫）：

| 模型 | 台灣華語，100 段 | 英語 | 整段輸出簡體 | 記憶體峰值 |
|---|---|---|---|---|
| `small` | 11.9% | 8.4%，73 段 | 100 段中 9 段 | 1.2 GB |
| `breeze-asr-25` | 6.6% | 5.3%，前 40 段 | 0 段 | 3.0 GB |

測試音檔：Common Voice zh-TW 25 測試集隨機 100 段（CC0-1.0）、LibriSpeech dev-clean 樣本（CC BY 4.0）。英語兩格的段數不同，不能直接相比；英語錯誤包含 `MISTER` 與 `Mr.` 這類寫法差異。Breeze-ASR-25 的訓練資料是否含這些錄音，未查證。

## 速度

Windows 11、8 核 16 緒的桌上型 CPU、Python 3.12，純 CPU。量測時機器被其他工作占滿（使用率 100%），所以是偏慢的數字；閒置時的速度沒有紀錄。

| 工作 | 處理時間除以音長 |
|---|---|
| `voice`，BreezyVoice | 6.2 到 7.8 |
| `transcribe`，`small` | 0.9（英語長句）到 2.0（約 3 秒的短句） |
| `transcribe`，`breeze-asr-25` | 4.3（英語長句）到 8.9（約 3 秒的短句） |

合成比即時慢。旁白有快取，文字、音色與語速不變就不會重唸。旁白程式的記憶體約 1.6 GB。在 `voice install` 之後，一支 6 秒、兩段旁白的企劃在同一台機器上跑完全部閘門，費時 347 秒，`provenance.json` 記有模型來源與授權；當時的音色是 `female_zh`。
