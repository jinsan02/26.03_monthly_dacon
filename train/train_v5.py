import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from tqdm.auto import tqdm

# ==========================================
# 1. 설정 (v7.1 Stable Tuning)
# ==========================================
CFG = {
    'IMG_SIZE': 224,
    'EPOCHS': 50,            # Early Stopping이 있으므로 넉넉히 설정
    'LEARNING_RATE': 5e-6,   # 긴급 수정: 더 낮게 설정하여 발산 방지
    'BATCH_SIZE': 16,        
    'SEED': 42,
    'MODEL_NAME': 'vit_tiny_patch16_224',
    'PATIENCE': 5            # 5회 연속 Loss 개선 안 되면 종료
}

def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

seed_everything(CFG['SEED'])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. 데이터 증강 및 데이터셋
# ==========================================
train_transform = transforms.Compose([
    transforms.Resize((CFG['IMG_SIZE'], CFG['IMG_SIZE'])),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(0.1, 0.1, 0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((CFG['IMG_SIZE'], CFG['IMG_SIZE'])),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

class V7Dataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform
        self.label_map = {'stable': 0, 'unstable': 1}

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sid = str(row['id'])
        f_type = "train" if "TRAIN" in sid else ("dev" if "DEV" in sid else "test")
        path = f"./data/{f_type}/{sid}"
        
        front = Image.open(os.path.join(path, "front.png")).convert("RGB")
        top = Image.open(os.path.join(path, "top.png")).convert("RGB")
        
        if self.transform:
            front = self.transform(front); top = self.transform(top)
            
        if "label" not in row: return [front, top]
        return [front, top], self.label_map[row['label']]

# ==========================================
# 3. 모델 정의
# ==========================================
class MultiViewViT_V7(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(CFG['MODEL_NAME'], pretrained=True, num_classes=0)
        dim = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.Linear(dim * 2, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1)
        )

    def forward(self, views):
        f1 = self.backbone(views[0])
        f2 = self.backbone(views[1])
        return self.classifier(torch.cat([f1, f2], dim=1))

# ==========================================
# 4. 실행 (Early Stopping 적용)
# ==========================================
if __name__ == '__main__':
    train_df = pd.read_csv('./data/train.csv')
    val_df = pd.read_csv('./data/dev.csv')
    test_df = pd.read_csv('./data/sample_submission.csv')

    train_loader = DataLoader(V7Dataset(train_df, train_transform), batch_size=CFG['BATCH_SIZE'], shuffle=True)
    val_loader = DataLoader(V7Dataset(val_df, test_transform), batch_size=CFG['BATCH_SIZE'])
    test_loader = DataLoader(V7Dataset(test_df, test_transform), batch_size=CFG['BATCH_SIZE'])

    model = MultiViewViT_V7().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=CFG['LEARNING_RATE'], weight_decay=0.1) # WD 상향
    # Label Smoothing 적용 (0.1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.1]).to(device))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG['EPOCHS'])
    
    if not os.path.exists('./models'): os.makedirs('./models')
    
    best_loss = float('inf')
    early_stop_cnt = 0

    print("\n🚀 [v7.1 Stable] 학습 시작 - 0.351점을 향한 정교한 튜닝")
    for epoch in range(1, CFG['EPOCHS'] + 1):
        model.train()
        for views, labels in tqdm(train_loader, desc=f"Epoch {epoch}"):
            views = [v.to(device) for v in views]; labels = labels.to(device).float()
            optimizer.zero_grad()
            loss = criterion(model(views).view(-1), labels)
            loss.backward(); optimizer.step()

        model.eval()
        v_probs, v_labels = [], []
        with torch.no_grad():
            for views, labels in val_loader:
                views = [v.to(device) for v in views]
                v_probs.extend(torch.sigmoid(model(views).view(-1)).cpu().numpy())
                v_labels.extend(labels.numpy())
        
        v_probs = np.array(v_probs)
        p = np.clip(v_probs, 1e-15, 1-1e-15)
        logloss = -np.mean(np.array(v_labels) * np.log(p) + (1-np.array(v_labels)) * np.log(1 - p))
        
        print(f"Epoch {epoch} | Val Loss: {logloss:.4f} (Best: {best_loss:.4f})")
        
        if logloss < best_loss:
            best_loss = logloss
            torch.save(model.state_dict(), './models/best_model_v7_1.pth')
            print(f"  >>> Best Model Saved!")
            early_stop_cnt = 0
        else:
            early_stop_cnt += 1
            if early_stop_cnt >= CFG['PATIENCE']:
                print(f"🛑 Early Stopping at Epoch {epoch}")
                break
        scheduler.step()

    # --- 추론 ---
    print("\n🎯 최종 추론 진행 중...")
    model.load_state_dict(torch.load('./models/best_model_v7_1.pth'))
    model.eval()
    final_probs = []
    with torch.no_grad():
        for views in tqdm(test_loader):
            views = [v.to(device) for v in views]
            p1 = torch.sigmoid(model(views).view(-1))
            p2 = torch.sigmoid(model([torch.flip(v, [3]) for v in views]).view(-1))
            final_probs.extend(((p1 + p2) / 2).cpu().numpy())

    submission = pd.DataFrame({'id': test_df['id'], 'unstable_prob': final_probs, 'stable_prob': 1 - np.array(final_probs)})
    submission.to_csv('submission_v7_1.csv', index=False)
    print(f"✅ 모든 과정 완료! 최저 손실: {best_loss:.4f}")