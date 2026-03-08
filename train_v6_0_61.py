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
# 1. 설정 (Model Capacity & Stability)
# ==========================================
CFG = {
    'IMG_SIZE': 224,
    'EPOCHS': 50,
    'LEARNING_RATE': 7e-6,   # 모델 체급이 커졌으므로 더 신중한 학습률 적용
    'BATCH_SIZE': 8,        # GPU 메모리 확보를 위해 배치 사이즈 조정
    'SEED': 42,
    'MODEL_NAME': 'vit_small_patch16_224', # tiny(5M) -> small(22M)로 지능 업그레이드
    'PATIENCE': 7            # 성능 개선이 7회 없으면 조기 종료
}

def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

seed_everything(CFG['SEED'])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. 데이터 증강 (구조적 특징 보존)
# ==========================================
train_transform = transforms.Compose([
    transforms.Resize((CFG['IMG_SIZE'], CFG['IMG_SIZE'])),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.1, 0.1, 0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((CFG['IMG_SIZE'], CFG['IMG_SIZE'])),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

class MultiViewDataset(Dataset):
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
        
        # Front와 Top 이미지 로드
        front = Image.open(os.path.join(path, "front.png")).convert("RGB")
        top = Image.open(os.path.join(path, "top.png")).convert("RGB")
        
        if self.transform:
            front = self.transform(front); top = self.transform(top)
            
        if "label" not in row: return [front, top]
        return [front, top], self.label_map[row['label']]

# ==========================================
# 3. 모델 정의 (Enhanced Architecture)
# ==========================================

class MultiViewViT_V8(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(CFG['MODEL_NAME'], pretrained=True, num_classes=0)
        dim = self.backbone.num_features
        
        self.classifier = nn.Sequential(
            nn.Linear(dim * 2, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 1)
        )

    def forward(self, views):
        f1 = self.backbone(views[0])
        f2 = self.backbone(views[1])
        return self.classifier(torch.cat([f1, f2], dim=1))

# ==========================================
# 4. 실행 루프
# ==========================================
if __name__ == '__main__':
    train_df = pd.read_csv('./data/train.csv')
    val_df = pd.read_csv('./data/dev.csv')
    test_df = pd.read_csv('./data/sample_submission.csv')

    train_loader = DataLoader(MultiViewDataset(train_df, train_transform), batch_size=CFG['BATCH_SIZE'], shuffle=True)
    val_loader = DataLoader(MultiViewDataset(val_df, test_transform), batch_size=CFG['BATCH_SIZE'])
    test_loader = DataLoader(MultiViewDataset(test_df, test_transform), batch_size=CFG['BATCH_SIZE'])

    model = MultiViewViT_V8().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=CFG['LEARNING_RATE'], weight_decay=0.1)
    
    # Label Smoothing을 통해 극단적인 예측 방지 및 안정적인 LogLoss 확보
    criterion = nn.BCEWithLogitsLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG['EPOCHS'])
    
    if not os.path.exists('./models'): os.makedirs('./models')
    best_loss = float('inf')
    early_stop_cnt = 0

    print(f"\n🚀 [v8 Final] {CFG['MODEL_NAME']} 학습 시작")
    for epoch in range(1, CFG['EPOCHS'] + 1):
        model.train()
        t_loss = 0
        for views, labels in tqdm(train_loader, desc=f"Epoch {epoch}"):
            views = [v.to(device) for v in views]; labels = labels.to(device).float()
            optimizer.zero_grad()
            loss = criterion(model(views).view(-1), labels)
            loss.backward(); optimizer.step()
            t_loss += loss.item()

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
            torch.save(model.state_dict(), './models/best_model_v8.pth')
            print("  >>> Best Model Saved!")
            early_stop_cnt = 0
        else:
            early_stop_cnt += 1
            if early_stop_cnt >= CFG['PATIENCE']:
                print(f"🛑 조기 종료 (Epoch {epoch})")
                break
        scheduler.step()

    # --- 추론 및 제출 ---
    print("\n🎯 최종 제출 파일 생성 중...")
    model.load_state_dict(torch.load('./models/best_model_v8.pth'))
    model.eval()
    final_probs = []
    with torch.no_grad():
        for views in tqdm(test_loader):
            views = [v.to(device) for v in views]
            # TTA 적용 (좌우 반전 평균)
            p1 = torch.sigmoid(model(views).view(-1))
            p2 = torch.sigmoid(model([torch.flip(v, [3]) for v in views]).view(-1))
            final_probs.extend(((p1 + p2) / 2).cpu().numpy())

    submission = pd.DataFrame({'id': test_df['id'], 'unstable_prob': final_probs, 'stable_prob': 1 - np.array(final_probs)})
    submission.to_csv('submission_v8.csv', index=False)
    print(f"✅ 모든 과정 완료! 최저 손실: {best_loss:.4f}")