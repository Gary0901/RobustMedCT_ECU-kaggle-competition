import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import os
import numpy as np
from PIL import Image
from tqdm import tqdm
from datetime import datetime 
import random # 導入 random 模組

# 引入 TensorBoard
from torch.utils.tensorboard import SummaryWriter

# 引入用於儲存圖像和輔助的 torchvision 模組
from torchvision.utils import save_image
from torchvision import transforms as T 

# 引入 Matplotlib 進行訓練曲線繪圖
try:
    import matplotlib.pyplot as plt
    # 設置中文顯示支持 (可選，如果您的環境支持)
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial'] 
    plt.rcParams['axes.unicode_minus'] = False
except ImportError:
    plt = None
    print("警告：未安裝 matplotlib。無法自動儲存訓練曲線圖。請運行 'pip install matplotlib'。")

# 引入 Swin Transformer 模型
import timm

# 引入 Albumentations 進行強數據增強
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ==============================================================================
# 0. 結果與日誌資料夾設定
# ==============================================================================

# 創建一個基於時間戳的運行名稱，用於區分不同的實驗
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_epochs50")
# 所有結果會儲存到 runs/YYYYMMDD_HHMMSS/
RESULTS_DIR = os.path.join('runs', RUN_ID) 
TENSORBOARD_LOG_DIR = os.path.join(RESULTS_DIR, 'tensorboard_logs')

# 新增圖片樣本資料夾
SAMPLE_IMAGES_DIR = os.path.join(RESULTS_DIR, 'sample_augmented_images')

# 建立資料夾
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(TENSORBOARD_LOG_DIR, exist_ok=True) # 建立 TensorBoard 專用資料夾
os.makedirs(SAMPLE_IMAGES_DIR, exist_ok=True) # 建立圖片樣本資料夾

print(f"訓練結果將儲存到: {RESULTS_DIR}")

# 設定模型儲存路徑
MODEL_SAVE_PATH = os.path.join(RESULTS_DIR, 'best_swin_robust_model.pth')
# 設定文字日誌路徑
LOG_FILE_PATH = os.path.join(RESULTS_DIR, 'training_log.txt')

# 初始化 TensorBoard Writer
writer = SummaryWriter(log_dir=TENSORBOARD_LOG_DIR)


# ==============================================================================
# 1. 數據集類別 (Dataset Class)
# ==============================================================================

class CTOrganDataset(Dataset):
    def __init__(self, data_root, csv_file, transform=None, image_dir_name='images_train'):
        """
        :param data_root: 包含 'images_train' 或 'images_val' 的目錄 (e.g., 'data/train')
        :param csv_file: 包含圖像名稱和標籤的 CSV 文件路徑 (e.g., 'data/train/labels_train.csv')
        :param transform: Albumentations 圖像轉換操作
        :param image_dir_name: 圖像資料夾名稱 ('images_train' 或 'images_val')
        """
        self.labels_frame = pd.read_csv(csv_file)
        self.image_dir = os.path.join(data_root, image_dir_name)
        self.transform = transform
        
        # 假設 CSV 格式為: ['filename', 'label']

    def __len__(self):
        return len(self.labels_frame)

    def __getitem__(self, idx):
        # 獲取圖像名稱和標籤
        img_name = self.labels_frame.iloc[idx, 0] 
        label = self.labels_frame.iloc[idx, 1]  
        
        # 讀取灰階圖像
        img_path = os.path.join(self.image_dir, img_name)
        # 使用 Pillow 讀取，並確保是灰階 (模式 'L')
        image = np.array(Image.open(img_path).convert('L')) 

        # Swin Transformer 預期三通道輸入，將灰階圖像複製成三通道 (H, W, 3)
        image_3channel = np.stack([image]*3, axis=-1)

        # 應用 Albumentations 增強 (它處理 numpy 陣列)
        if self.transform:
            augmented = self.transform(image=image_3channel)
            image_tensor = augmented['image']
        else:
            # 如果沒有 transform，手動進行 ToTensor 和 Normalize (如果需要)
            image_tensor = ToTensorV2()(image=image_3channel)['image']


        # 返回圖像 tensor 和標籤 (長整數)
        return image_tensor.float(), torch.tensor(label, dtype=torch.long)

# ==============================================================================
# 2. 穩健性數據增強策略 (Augmentations)
# ==============================================================================

# ImageNet 預訓練模型的標準化參數
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# --- 訓練數據增強：模擬噪音、模糊、數位變造以提升穩健性關鍵 ---
train_augments = A.Compose([
    # 基礎增強
    A.Resize(224, 224), # Swin Transformer 標準輸入尺寸
    A.HorizontalFlip(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=10, p=0.7),
    
    # 修正 Albumentations 警告：使用兼容參數
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),            # 機器噪音: var_limit 已經是正確的現代參數
    A.Blur(blur_limit=3, p=0.3),                           # 輕微模糊
    A.MotionBlur(blur_limit=3, p=0.2),                     # 輕微運動模糊
    A.RandomBrightnessContrast(p=0.3),                     # 掃描參數變化
    # 使用 Albumentations 推薦的 Dropout 參數
    A.CoarseDropout(max_holes=8, max_height=8, max_width=8, p=0.2, mask_fill=0), # 模擬數位缺失或偽影
    
    # 轉換與正規化
    A.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ToTensorV2() # 轉為 Tensor
])

# --- 驗證數據增強：僅進行尺寸調整和正規化 ---
val_augments = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ToTensorV2()
])

# ==============================================================================
# 2.5 CutMix/Mixup 輔助函數 (整合 CutMix 與 Mixup)
# ==============================================================================

def rand_bbox(size, lam):
    """生成隨機邊界框用於 CutMix"""
    W = size[2] # 圖像寬度
    H = size[3] # 圖像高度
    cut_rat = np.sqrt(1. - lam)
    cut_w = np.int64(W * cut_rat) 
    cut_h = np.int64(H * cut_rat)

    # 隨機中心點
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2

def cutmix_data(x, y, alpha=0.5, use_cuda=True):
    """返回 CutMix 混合後的輸入, 目標, 和 lambda"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size()[0]
    if use_cuda:
        index = torch.randperm(batch_size).to(x.device) # 確保索引在正確的設備上
    else:
        index = torch.randperm(batch_size)

    # 執行 CutMix
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    mixed_x = x.clone()
    mixed_x[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]

    # 調整 lambda
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_data(x, y, alpha=0.5, use_cuda=True):
    """返回 Mixup 混合後的輸入, 目標, 和 lambda"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    if use_cuda:
        index = torch.randperm(batch_size).to(x.device) # 確保索引在正確的設備上
    else:
        index = torch.randperm(batch_size)

    # 執行 Mixup 混合
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixed_criterion(criterion, pred, y_a, y_b, lam):
    """混合標籤的損失函數 (適用於 CutMix/Mixup)"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ==============================================================================
# 3. 初始化數據集和模型
# ==============================================================================

# 設定路徑參數 (請根據您的實際環境修改)
DATA_ROOT = os.path.expanduser('~/MIP/hw/data') 
TRAIN_ROOT = os.path.join(DATA_ROOT, 'train')
VAL_ROOT = os.path.join(DATA_ROOT, 'val')
TRAIN_CSV = os.path.join(TRAIN_ROOT, 'labels_train.csv')
VAL_CSV = os.path.join(VAL_ROOT, 'labels_val.csv')

NUM_CLASSES = 11 # 腹部 CT 器官類別數量
# 修正: BATCH_SIZE 應根據您的顯存調整。64 對 Swin-Base 可能太高，這裡暫時使用 16。
BATCH_SIZE = 64 
LEARNING_RATE = 1e-4 # 略微提高學習率，加速 Fine-tuning
NUM_EPOCHS = 30 # 增加 Epochs 數量以保證 Swin-Base 充分訓練
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 數據載入器 ---
train_dataset = CTOrganDataset(data_root=TRAIN_ROOT, csv_file=TRAIN_CSV, 
                               transform=train_augments, image_dir_name='images_train')
val_dataset = CTOrganDataset(data_root=VAL_ROOT, csv_file=VAL_CSV, 
                             transform=val_augments, image_dir_name='images_val')

# 注意: num_workers 設置為 4 是合理的，但如果遇到 I/O 瓶頸，可嘗試調整。
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4) 
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)


# --- 模型初始化 ---
def initialize_swin_model(num_classes):
    # 使用 Swin-Base 版本
    model = timm.create_model('swin_base_patch4_window7_224', 
                              pretrained=True, # 載入 ImageNet 預訓練權重
                              num_classes=num_classes) # 自動修改分類頭輸出類別
    return model

model = initialize_swin_model(NUM_CLASSES).to(DEVICE)


# ==============================================================================
# 4. 定義損失、優化器和學習率排程
# ==============================================================================

# 穩健性策略：使用 Label Smoothing Cross-Entropy 降低過度擬合
criterion = nn.CrossEntropyLoss(label_smoothing=0.15) # 提高平滑度至 0.15

# 推薦使用 AdamW 優化器 (Transformer 首選)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)

# 學習率排程 (使用 Cosine Annealing 幫助模型收斂並提升泛化)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)


# ==============================================================================
# 5. 訓練與驗證函數
# ==============================================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    # 修正: 初始化為 CUDA 上的浮點數 Tensor，確保與 lam * sum(...) 的結果類型一致
    correct_predictions = torch.tensor(0.0, dtype=torch.float64).to(device) 
    batch_loss_list = []
    
    # --- 超參數調整區 ---
    MIX_CUT_ALPHA = 0.5         # Beta 分佈參數 (建議 0.5)
    MIX_CUT_PROB = 0.8          # 總應用機率 (80% 的 Batch 會使用 CutMix/Mixup)
    
    use_cuda = device.type == 'cuda'
    
    for inputs, labels in tqdm(loader, desc="Training"):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        
        r = np.random.rand(1)
        if r < MIX_CUT_PROB: # 80% 機率執行混合策略
            # 50% 機率選擇 CutMix, 50% 機率選擇 Mixup
            is_cutmix = random.choice([True, False])
            
            if is_cutmix:
                # lam 來自 CutMix/Mixup，為浮點數
                inputs, targets_a, targets_b, lam = cutmix_data(inputs, labels, MIX_CUT_ALPHA, use_cuda)
            else:
                inputs, targets_a, targets_b, lam = mixup_data(inputs, labels, MIX_CUT_ALPHA, use_cuda)

            outputs = model(inputs)
            # 使用混合損失函數
            loss = mixed_criterion(criterion, outputs, targets_a, targets_b, lam)
            
            # 修正: 確保準確度計算的結果是浮點數，並與 correct_predictions 類型匹配
            _, preds = torch.max(outputs, 1)
            # targets_a.data 和 targets_b.data 是 Long 類型，需要轉換
            correct_predictions += (lam * torch.sum(preds == targets_a.data).double().to(device) + 
                                    (1 - lam) * torch.sum(preds == targets_b.data).double().to(device))

        else: # 20% 機率使用標準訓練
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            _, preds = torch.max(outputs, 1)
            correct_predictions += torch.sum(preds == labels.data).double().to(device) # 確保轉換為浮點數
        
        # --- 標準反向傳播 ---
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        batch_loss_list.append(loss.item())

    # 計算 Epoch 準確度，並在最後轉換回 Python 浮點數
    epoch_loss = running_loss / len(loader.dataset) 
    epoch_acc = correct_predictions.item() / len(loader.dataset) # 使用 .item() 獲取 Python 浮點數
    return epoch_loss, epoch_acc, batch_loss_list

def validate_model(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct_predictions = 0
    
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc="Validation"):
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            
            _, preds = torch.max(outputs, 1)
            correct_predictions += torch.sum(preds == labels.data).item() # 使用 .item() 直接累積 Python 整數

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = correct_predictions / len(loader.dataset) # Python 浮點數除法
    return epoch_loss, epoch_acc

# ==============================================================================
# 6. 主訓練循環
# ==============================================================================

def denormalize_and_save_samples(images, mean, std, output_dir, max_samples=8):
    """將 Tensor 圖像進行去正規化並存儲。"""
    
    # 創建 Denormalization Transform
    inv_normalize = T.Normalize(
        mean=[-m/s for m, s in zip(mean, std)],
        std=[1/s for s in std]
    )
    
    # 選擇前 max_samples 張圖像
    num_to_save = min(max_samples, images.size(0))
    
    for i in range(num_to_save):
        img_tensor = images[i].clone().cpu()
        # 執行去正規化
        denorm_img = inv_normalize(img_tensor)
        
        # 確保值在 [0, 1] 範圍內，以便 save_image 正確處理
        denorm_img = torch.clamp(denorm_img, 0, 1)
        
        # 儲存圖片
        filename = f"sample_augmented_{i}.png"
        save_image(denorm_img, os.path.join(output_dir, filename))
    
    print(f"已儲存 {num_to_save} 張帶有強增強效果的樣本圖像到 {output_dir}")


def parse_log_and_plot(log_path, output_dir):
    """
    從文字日誌中解析數據並使用 Matplotlib 繪製曲線圖。
    在訓練結束時被調用。
    """
    if plt is None:
        print("無法繪圖，因為 Matplotlib 未安裝。")
        return

    epochs = []
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    is_new_epoch = False
    
    try:
        with open(log_path, 'r') as f:
            for line in f:
                # 處理可能的重複列印問題，只解析 Epoch 訊息
                if line.strip().startswith('Epoch') and not line.strip().startswith('Val Loss'):
                    is_new_epoch = True
                    try:
                        # 解析 Epoch 號碼
                        epoch = int(line.split('/')[0].split('Epoch ')[1].strip())
                        epochs.append(epoch)
                    except:
                        is_new_epoch = False
                        continue
                
                elif is_new_epoch and line.strip().startswith('Train Loss:'):
                    try:
                        # 解析 Train Loss 和 Train Acc
                        parts = line.split('|')
                        # 移除開頭的空白並轉換為浮點數
                        train_loss = float(parts[0].split('Train Loss:')[1].strip())
                        train_acc = float(parts[1].split('Train Acc:')[1].strip())
                        train_losses.append(train_loss)
                        train_accs.append(train_acc)
                    except:
                        pass
                
                elif is_new_epoch and line.strip().startswith('Val Loss:'):
                    try:
                        # 解析 Val Loss 和 Val Acc
                        parts = line.split('|')
                        val_loss = float(parts[0].split('Val Loss:')[1].strip())
                        val_acc = float(parts[1].split('Val Acc:')[1].strip())
                        val_losses.append(val_loss)
                        val_accs.append(val_acc)
                        is_new_epoch = False # End of metric block for this epoch
                    except:
                        pass
    except FileNotFoundError:
        print(f"錯誤：找不到日誌檔案 {log_path}，無法繪製圖表。")
        return


    # 檢查數據是否齊全
    min_len = min(len(epochs), len(train_losses), len(val_losses), len(train_accs), len(val_accs))
    epochs = epochs[:min_len]
    train_losses = train_losses[:min_len]
    val_losses = val_losses[:min_len]
    train_accs = train_accs[:min_len]
    val_accs = val_accs[:min_len]

    if not epochs:
        print("警告：日誌解析失敗或數據為空，無法繪製圖表。")
        return

    # --- 繪製 Loss 曲線 ---
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_losses, label='Train Loss (訓練損失)', marker='o', markersize=4, linestyle='-')
    plt.plot(epochs, val_losses, label='Validation Loss (驗證損失)', marker='x', markersize=4, linestyle='--')
    plt.title('Loss Curve (Swin-Base Training) 損失曲線', fontsize=14)
    plt.xlabel('Epoch (訓練輪數)', fontsize=12)
    plt.ylabel('Loss (損失)', fontsize=12)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'loss_curve.png'))
    plt.close() # 關閉 figure 以釋放內存

    # --- 繪製 Accuracy 曲線 ---
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_accs, label='Train Accuracy (訓練準確度)', marker='o', markersize=4, linestyle='-')
    plt.plot(epochs, val_accs, label='Validation Accuracy (驗證準確度)', marker='x', markersize=4, linestyle='--')
    plt.title('Accuracy Curve (Swin-Base Training) 準確度曲線', fontsize=14)
    plt.xlabel('Epoch (訓練輪數)', fontsize=12)
    plt.ylabel('Accuracy (準確度)', fontsize=12)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'accuracy_curve.png'))
    plt.close()

    print(f"訓練曲線圖已儲存到 {output_dir}")


print(f"--- 開始訓練 Swin Transformer (Device: {DEVICE}) ---")

# --- 儲存訓練集樣本 (展示數據增強效果) ---
try:
    # 獲取第一批次的圖像
    sample_inputs, _ = next(iter(train_loader)) 
    denormalize_and_save_samples(sample_inputs, NORM_MEAN, NORM_STD, SAMPLE_IMAGES_DIR, max_samples=8)
except Exception as e:
    print(f"警告：無法儲存樣本圖像。請檢查 DataLoader 是否為空。錯誤: {e}")


best_val_acc = 0.0
global_step = 0

for epoch in range(NUM_EPOCHS):
    
    train_loss, train_acc, batch_losses = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
    val_loss, val_acc = validate_model(model, val_loader, criterion, DEVICE)
    
    # --- TensorBoard 記錄 Batch 級別損失 ---
    for b_loss in batch_losses:
        writer.add_scalar('Train/Batch_Loss', b_loss, global_step)
        global_step += 1
    
    # --- TensorBoard 記錄 Epoch 級別指標 ---
    writer.add_scalar('Metrics/Train_Loss', train_loss, epoch)
    writer.add_scalar('Metrics/Train_Acc', train_acc, epoch)
    writer.add_scalar('Metrics/Val_Loss', val_loss, epoch)
    writer.add_scalar('Metrics/Val_Acc', val_acc, epoch)
    writer.add_scalar('Learning_Rate', scheduler.get_last_lr()[0], epoch)
    
    # 更新學習率
    scheduler.step()
    
    # --- 輸出至控制台與文字日誌 ---
    log_message = (
        f"\nEpoch {epoch+1}/{NUM_EPOCHS}:\n"
        f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}\n"
        f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}\n"
    )
    print(log_message, end='')
    
    # 寫入文字日誌檔案
    with open(LOG_FILE_PATH, 'a') as f:
        f.write(log_message)
    
    # 儲存最佳模型 (基於驗證集準確度)
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        save_msg = f"  >>> 儲存新的最佳模型，準確度：{best_val_acc:.4f}\n"
        print(save_msg, end='')
        with open(LOG_FILE_PATH, 'a') as f:
            f.write(save_msg)

# 訓練結束後關閉 writer
writer.close()
print("--- 訓練完成 ---")

# --- 訓練完成後，自動繪製並儲存圖表 ---
parse_log_and_plot(LOG_FILE_PATH, RESULTS_DIR)

print(f"\n請在終端機中運行以下命令以啟動 TensorBoard 儀表板，進行互動式分析：")
print(f"tensorboard --logdir runs")

print(f"\n模型權重與圖表已儲存至: {RESULTS_DIR}")
