# AI CUP 2026 秋季賽：圍棋棋力與風格預測競賽—競賽一：從圍棋棋譜集辨識玩家

本專案基於官方基準框架 [AILAB-NDHU/AICup-2026-Tutorial](https://github.com/AILAB-NDHU/AICup-2026-Tutorial) 進行改良，透過調整 Triplet Margin Loss 度量邊際約束、設計穩定的多進程資料載入與快取管線，並於推論階段導入**雙重 L2 正規化（Dual L2 Normalization）**，以提升跨對局長度與多測試池（含一般測試集與稀疏測試集）之玩家辨識表現。

---

## 1. 環境安裝與配置

* **作業系統**：Ubuntu Linux（Google Colab Pro 執行環境；亦相容於一般 Linux / Windows 環境）
* **程式語言**：Python 3.10+
* **硬體需求**：具備 CUDA 支援之 NVIDIA GPU（建議 8 GB VRAM 以上，本實驗使用 NVIDIA L4 GPU）與多核心 CPU

### 安裝步驟
1. 下載本專案程式碼並進入專案目錄：
   ```bash
   git clone <https://github.com/tori-az/AICUP-2026-Player-Identification.git>
   cd <AICUP-2026-Player-Identification>
   ```
2. 安裝相依套件（建議依據系統 CUDA 版本安裝對應之 PyTorch）：
   ```bash
   pip install -r requirements.txt
   ```

---

## 2. 專案目錄與資料集擺放結構

所有路徑皆採**相對路徑（`./`）**設計，第三方用戶無需修改程式碼內的資料夾名稱，只需將 AI CUP 官方競賽資料集放入專案根目錄的 `training/` 與 `tests/` 資料夾即可執行：

```text
.
├── player-identification.ipynb     # 主程式（特徵擷取、模型訓練、雙重 L2 正規化推論）
├── network.py                      # GoPlayerResNet 殘差卷積神經網路架構定義
├── utils.py                        # SGFParsePlayerIdentification 棋譜特徵解析器
├── requirements.txt                # Python 相依套件清單
├── README.md                       # 環境配置、模塊輸入/輸出說明與重現指南
├── history.csv                     # 8 回合訓練損失與耗時紀錄對照檔
├── training/                       # [需自行放入] AI CUP 官方訓練集 CSV 檔案
├── tests/                          # [需自行放入] AI CUP 官方四個測試池 CSV 檔案 (pub, priv, pub2, priv2)
├── player-features/                # [執行後自動建立] 壓縮特徵檔 (.npy.gz)
└── player-trained-models/          # [執行後自動建立] 模型檢查點 (epoch_k.pth, best_model.pth)
```

> **雲端硬碟相容性說明**：`player-identification.ipynb` 內建環境偵測機制，僅在偵測到 Google Colab 掛載之 `/content/drive/MyDrive` 目錄時，才會於 Colab 虛擬機暫存空間自動還原 `features.tar.gz` 快取並透過 `shutil` 備份權重、歷程與提交檔；於本機環境執行時會自動略過雲端步驟，並將所有檢查點與預測結果完整輸出至相對路徑（`./player-trained-models/` 與 `./submission_player.csv`）。

---

## 3. 重要模塊輸入／輸出說明

| 模塊 / 函式名稱 | 所屬檔案 | 功能說明 | 輸入 (Input) | 輸出 (Output) |
| :--- | :--- | :--- | :--- | :--- |
| `SGFParsePlayerIdentification.extract_features()` | `utils.py` | 依執子顏色將單局 SGF 棋譜逐手轉換為多通道棋盤狀態視窗 | `sgf` (`str`)、`color` (`'b'`/`'w'`)、`mode` (`'inference'`) | `np.ndarray` (`uint8`)，形狀為 `(N, 17, 19, 19)`，`N` 為該局有效視窗數 |
| `extract_all()` | `player-identification.ipynb` | 多進程平行擷取訓練集棋譜特徵、執行空檔大小檢查並合併玩家索引 | 過濾後之訓練集 `df` (`pd.DataFrame`) | `./player-features/*.npy.gz` 壓縮特徵檔與 `./player_index.json` 索引表 |
| `TripletDataset` | `player-identification.ipynb` | 依據玩家索引動態隨機抽樣同玩家異局與不同玩家之三元組樣本 | `player_index.json` 索引檔、`STEPS_PER_EPOCH`、`BATCH_SIZE` | `(Anchor, Positive, Negative)` 三組批次張量，各自形狀 `(300, 17, 19, 19)` |
| `GoPlayerResNet` | `network.py` | 殘差卷積神經網路主幹，將棋盤視窗映射為連續風格向量 | 批次棋盤視窗張量 `(B, 17, 19, 19)` (`float32`) | 風格嵌入向量 `(B, 256)` (`float32`) |
| `train_step()` | `player-identification.ipynb` | 合併三路輸入執行單次前向傳播（支援 CUDA `bfloat16` 混合精度）、計算 Triplet Margin Loss 並更新權重 | `model`、`optimizer`、`criterion`、`batch` `(Anchor, Positive, Negative)` | 該批次之純量訓練損失值 (`float`) |
| `embed()` | `player-identification.ipynb` | 於推論階段分批（`GPU_BATCH = 4096`）將視窗張量送入 GPU 萃取特徵向量 | `model`、單局視窗陣列 `arr` `(N, 17, 19, 19)` | `np.ndarray` (`float32`)，形狀為 `(N, 256)` |
| `mean_embeddings()` | `player-identification.ipynb` | **雙重 L2 正規化彙整**：先對單一視窗向量做 L2 正規化後加總平均，再對玩家重心做二次 L2 正規化 | `model`、多進程池 `pool`、`jobs` `(sgf, color)` 列表、`keys` 編號列表 | 字典 `{key: 256維單位向量}`（L2 範數嚴格為 `1.0`） |
| `predict()` | `player-identification.ipynb` | 計算查詢向量與候選庫重心之歐氏距離，依序輸出 Top-5 預測候選玩家 | 最佳模型權重路徑 `weights_path`、輸出路徑 `out_path` | `submission_player.csv`（共 1,600 題，欄位為 `question_id, top_1 ~ top_5`） |

---

## 4. 除錯、重新訓練與重現結果步驟

請於專案根目錄啟動 Jupyter Notebook、JupyterLab 或 Google Colab，開啟 `player-identification.ipynb` 並依序執行各程式碼區塊：

1. **環境檢查與全域參數設定**（已固定隨機種子確保實驗可重現性）：
   * `SEED = 42`（同步固定 NumPy、PyTorch CPU 與 CUDA 亂數種子）
   * `BATCH_SIZE = 300`、`LEARNING_RATE = 2e-4`、`MARGIN = 0.6`
   * `NUM_EPOCHS = 8`、`STEPS_PER_EPOCH = 15_000`（總訓練量 120,000 步）
   * `NPROC = 8`（推論與特徵抽取之多進程數，可依執行機器 CPU 核心數調整）
   * **除錯提醒**：訓練用 `DataLoader` 已將 `num_workers` 限制為 `min(4, NPROC)`，避免高核心數環境在多行程預讀大 Batch 時觸發 `/dev/shm` 共享記憶體溢位崩潰。
2. **特徵前處理（`# 1. Feature Extraction`）**：
   * 讀取 `./training/` 內各棋力等級 CSV 檔並濾除局數低於 `MIN_GAMES = 2` 之玩家，平行轉換儲存為 `./player-features/*.npy.gz` 並生成 `./player_index.json`（程式內建快取檢查，若目錄內已存在索引檔將自動跳過重複抽取）。
3. **資料載入與模型訓練（`# 2. Data Loader` 與 `# 3. Model Training`）**：
   * 執行 8 回合端對端訓練（AdamW 優化器與 `bfloat16` 混合精度），每回合結束自動儲存 `./player-trained-models/epoch_k.pth`，並於平均訓練損失創新低時覆寫更新 `./player-trained-models/best_model.pth`，全部結束後匯出 `history.csv`（參考隨附之 `history.csv`，第 1 回合平均損失為 `0.5187`，第 8 回合收斂至 `0.3503`）。
4. **雙重 L2 正規化推論（`# 4. Inference`）**：
   * 執行 `predict(f'{CKPT_DIR}/best_model.pth', './submission_player.csv')`，依序對 `pub`、`priv`、`pub2`、`priv2` 四個獨立測試池完成推論（四池候選庫嚴格隔離），於專案根目錄產出最終提交檔案 `submission_player.csv`。

---

## 5. 外部資源與生成式 AI 使用揭露

* **官方基準程式碼**：[AILAB-NDHU/AICup-2026-Tutorial](https://github.com/AILAB-NDHU/AICup-2026-Tutorial)（沿用 `network.py` 之 `GoPlayerResNet` 與 `utils.py` 之 `SGFParsePlayerIdentification`）。
* **預訓練模型與額外資料集**：無。本專案未使用任何預訓練模型權重，亦未使用官方提供以外之任何額外資料集。
* **生成式 AI 輔助說明**：本團隊於程式除錯、推論正規化數學驗證及文件整理過程中，有使用 Google Gemini 輔助討論與撰寫；所有模型訓練、參數定案、程式碼調整與實驗結果均由本團隊獨立執行並驗證無誤。
