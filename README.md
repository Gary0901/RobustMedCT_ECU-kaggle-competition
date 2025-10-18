### 1. 專案概述 (Project Overview)
本專案旨在重現 RobustMedCT_ECU 穩健性醫學影像分類挑戰（Kaggle Link: [https://www.kaggle.com/competitions/robust-med-ct-2025/overview]）的最佳結果。我們採用 Swin Transformer Base 作為骨幹網絡，並結合強大的**混合數據擴展（CutMix/Mixup）和標籤平滑（Label Smoothing**策略，以確保模型在面對噪音、模糊或數位變造的醫學影像時，仍能維持高準確性和穩健性。模型架構： Swin Transformer Base最佳準確度： 0.95291 ([Public leaderboard])

### 2. 環境設定 (Setup and Installation)
本專案建議使用 Python 虛擬環境（如 venv 或 conda）來確保依賴項的隔離。

2.1 建立虛擬環境Bash# 建立新的 venv 環境 (如果使用 venv)
```
python -m venv robust_env
source robust_env/bin/activate  # macOS/Linux
robust_env\Scripts\activate     # Windows
```

或者使用 conda 建立環境
```
conda create -n robust_env python=3.9
conda activate robust_env
```

2.2 安裝依賴項所有必要的 Python 套件已列於 requirements.txt 中。
```
pip install -r requirements.txt
```

2.3 硬體要求GPU： 建議至少 12GB 顯存 (VRAM) 的 NVIDIA GPU（如 RTX 3060 或更高版本）以訓練 Swin-Base 模型。

CUDA： 請確保您的環境已正確安裝 CUDA 11.x 或更高版本。

### 3. 數據準備 (Data Preparation)
由於版權限制，原始數據集無法直接提供，使用者需自行從競賽頁面下載。下載數據： 請從 Kaggle 競賽頁面下載完整的訓練和測試數據集。

```
# (如果使用 Kaggle CLI)
kaggle competitions download -c robust-med-ct-2025
```

檔案結構： 請將下載的數據組織成以下目錄結構：
```
/project_root
├── data/
│   ├── train/        # 包含訓練影像
│   ├── test/         # 包含測試影像
│   ├── val/  
│   └── labels/
├── requirements.txt
├── train_swin_cutmix_mixup.py          # 您的訓練腳本
├── inference_swin.py
└── README.md
```

### 4. 模型訓練 (Training the Model)
您可以使用我們在報告中展示的最佳參數配置來重現訓練過程。最佳參數配置 (Optimal Configuration - 實驗 D)執行訓練腳本請確保您已經有了能夠執行訓練過程的 Python 腳本（例如 train_swin_cutmix_mixup.py ）。
```
範例命令：執行訓練
python CUDA_VISIBLE_DEVICES=0 train_swin_cutmix_mixup.py 
```

### 5. 模型推論 (inference)
記得優先去更改inference code中的訓練好的 .pth 模型權重路徑。
```
範例命令：執行訓練
python CUDA_VISIBLE_DEVICES=0 inference_swin.py 
```

### 6. 聯繫方式 (Contact)
如果您在重現本工作時遇到任何問題，請透過以下方式聯繫：作者： [章程睿/garychang777]Email： [gary50132@gmail.com]