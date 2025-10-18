import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from datetime import datetime # 引入 datetime 模組

# ==============================================================================
# 0. 推理設定與常數 (Reuse Constants from train_swin.py)
# ==============================================================================

# 這些常數必須與訓練時的設定一致
NUM_CLASSES = 11 
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ImageNet 標準化參數
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# ==============================================================================
# 1. 數據集類別 (專門用於測試/推理)
# ==============================================================================

class CTOrganTestDataset(Dataset):
    """
    用於載入沒有標籤（Label）的測試影像。
    """
    def __init__(self, data_root, filenames, transform=None):
        """
        :param data_root: 包含 'images_test' 的目錄 (e.g., 'data/test')
        :param filenames: 包含所有測試影像檔名的 DataFrame 或 List
        :param transform: Albumentations 圖像轉換操作
        """
        self.image_dir = os.path.join(data_root, 'images')
        self.filenames = filenames
        self.transform = transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        # 獲取圖像名稱
        # 這裡仍然需要 img_name 來構建 img_path
        img_name = self.filenames.iloc[idx]['filename']
        img_path = os.path.join(self.image_dir, img_name)
        
        # 讀取灰階圖像
        try:
            image = np.array(Image.open(img_path).convert('L')) 
        except FileNotFoundError:
            print(f"錯誤：找不到圖像文件在 {img_path}。請檢查目錄結構。")
            # 返回 None 和索引，以便 collate_fn 處理
            return None, idx

        # 將灰階圖像複製成三通道 (H, W, 3)
        image_3channel = np.stack([image]*3, axis=-1)

        # 應用 Albumentations 轉換
        if self.transform:
            augmented = self.transform(image=image_3channel)
            image_tensor = augmented['image']
        else:
            image_tensor = ToTensorV2()(image=image_3channel)['image']

        # 返回圖像 tensor 和當前索引 (作為 Kaggle 提交的 'index' 列)
        return image_tensor.float(), idx # 返回索引而不是檔名

# 數據加載失敗時的處理
def collate_fn_test(batch):
    batch = list(filter(lambda x: x[0] is not None, batch))
    if not batch:
        return None, None
    # 從 batch 中分離圖像 Tensor 和索引 (index)
    images = torch.utils.data.dataloader.default_collate([item[0] for item in batch])
    indices = [item[1] for item in batch]
    return images, indices

# ==============================================================================
# 2. 數據轉換 (與訓練時的驗證集保持一致)
# ==============================================================================

test_augments = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ToTensorV2()
])

# ==============================================================================
# 3. 模型初始化 (與訓練腳本保持一致)
# ==============================================================================

def initialize_swin_model(num_classes):
    """載入與訓練腳本中使用的 Swin-T 模型結構"""
    model = timm.create_model('swin_base_patch4_window7_224',
                              pretrained=False, 
                              num_classes=num_classes)
    return model

# ==============================================================================
# 4. 推理主函數
# ==============================================================================

def run_inference(model_path, data_root, output_csv_path):
    """
    執行模型的推理並輸出提交文件
    :param model_path: 訓練好的 .pth 模型權重路徑
    :param data_root: 測試數據的根目錄
    :param output_csv_path: 輸出提交文件的路徑
    """
    print(f"--- 開始推理 (Device: {DEVICE}) ---")
    
    # --- 載入模型 ---
    model = initialize_swin_model(NUM_CLASSES)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval() 
    print(f"成功載入模型權重: {model_path}")

    # --- 準備數據 ---
    TEST_ROOT = os.path.join(data_root, 'test')
    TEST_IMAGE_DIR = os.path.join(TEST_ROOT, 'images')

    # 獲取所有測試集檔名，並排序以確保索引一致性
    test_filenames_list = sorted([f for f in os.listdir(TEST_IMAGE_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))])
    
    # 將檔名轉換為 DataFrame，這是為了讓 Dataset 能夠使用 iloc[idx] 查找
    test_filenames_df = pd.DataFrame({'filename': test_filenames_list})

    test_dataset = CTOrganTestDataset(data_root=TEST_ROOT, filenames=test_filenames_df, transform=test_augments)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, collate_fn=collate_fn_test)

    all_predictions = []
    all_indices = [] # 儲存圖像的原始索引

    # --- 執行預測 ---
    with torch.no_grad():
        for inputs, indices in tqdm(test_loader, desc="Inference"):
            if inputs is None: 
                continue
                
            inputs = inputs.to(DEVICE)
            
            outputs = model(inputs)
            # 獲取最高機率的類別索引 (即分類結果)
            _, predicted_labels = torch.max(outputs, 1) 
            
            all_predictions.extend(predicted_labels.cpu().tolist())
            all_indices.extend(indices) # 收集索引

    # --- 創建提交文件 (符合您的 'index,id' 格式) ---
    submission_df = pd.DataFrame({
        'index': all_indices,
        'id': all_predictions
    })
    
    # 重新排序以確保提交文件按遞增的 index 順序排列（如果 dataloader 沒有返回完全有序）
    submission_df = submission_df.sort_values(by='index').reset_index(drop=True)


    submission_df.to_csv(output_csv_path, index=False)
    
    print(f"--- 推理完成 ---")
    print(f"提交文件已創建: {output_csv_path}")


if __name__ == '__main__':
    
    # 設置模型路徑。您需要手動輸入訓練腳本輸出的 RESULTS_DIR 路徑。
    # 範例: 如果您的訓練結果在 runs/20251012_230000/
    
    # TODO: 請將 'YOUR_RUN_ID_HERE' 替換為實際的運行時間戳，例如 '20251012_230000'
    LATEST_RUN_ID = '20251015_104201_epochs50' 
    
    BEST_MODEL_PATH = os.path.join('runs', LATEST_RUN_ID, 'best_swin_robust_model.pth')
    
    # 測試集目錄 (與訓練腳本中的 DATA_ROOT 保持一致)
    DATA_ROOT = os.path.expanduser('~/MIP/hw/data') 

    # 輸出 CSV 將放置在該次推理的 RUN_ID 資料夾中
    INFERENCE_OUTPUT_DIR = os.path.join('inference_runs', datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(INFERENCE_OUTPUT_DIR, exist_ok=True)
    SUBMISSION_CSV = os.path.join(INFERENCE_OUTPUT_DIR, 'submission_epochs50.csv')

    # 檢查模型檔案是否存在
    if not os.path.exists(BEST_MODEL_PATH):
        print(f"錯誤: 找不到模型檔案在 {BEST_MODEL_PATH}")
        print("請確保您已運行 train_swin.py 且將 LATEST_RUN_ID 替換為正確的值。")
    else:
        run_inference(BEST_MODEL_PATH, DATA_ROOT, SUBMISSION_CSV)
