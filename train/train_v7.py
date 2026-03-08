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
from sklearn.model_selection import StratifiedKFold

# ==========================================
# 1. 설정 (v7 K-Fold Strategy)
# ==========================================
CFG = {
    'IMG_SIZE': 224,
    'EPOCHS': 20,           # 각 Fold 당 학습 횟수
    'LEARNING_RATE': 5e-6,  # 정밀한 학습을 위한 낮은 학습률
    'BATCH_SIZE': 8,        # vit_small 메모리 고려
    'SEED': 42,
    'N_FOLDS': 5,           # 5-Fold 교차 검증
    'MODEL_NAME': 'vit_small_patch16_224'
}

def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(CFG['SEED'])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. 데이터셋 및 증강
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
        # 경로 자동 탐색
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
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(512, 1)
        )

    def forward(self, views):
        f1 = self.backbone(views[0])
        f2 = self.backbone(views[1])
        return self.classifier(torch.cat([f1, f2], dim=1))

# ==========================================
# 4. K-Fold 학습 및 앙상블 실행
# ==========================================
if __name__ == '__main__':
    train_orig = pd.read_csv('./data/train.csv')
    test_df = pd.read_csv('./data/sample_submission.csv')
    
    # 5-Fold 분할
    skf = StratifiedKFold(n_splits=CFG['N_FOLDS'], shuffle=True, random_state=CFG['SEED'])
    
    if not os.path.exists('./models'): os.makedirs('./models')
    
    fold_results = []
    
    # --- 학습 단계 ---
    for fold, (train_idx, val_idx) in enumerate(skf.split(train_orig, train_orig['label'])):
        print(f"\n# 📂 Fold {fold+1}/{CFG['N_FOLDS']} 시작")
        
        train_loader = DataLoader(MultiViewDataset(train_orig.iloc[train_idx], train_transform), batch_size=CFG['BATCH_SIZE'], shuffle=True)
        val_loader = DataLoader(MultiViewDataset(train_orig.iloc[val_idx], test_transform), batch_size=CFG['BATCH_SIZE'])
        
        model = MultiViewViT_V7().to(device)
        optimizer = optim.AdamW(model.parameters(), lr=CFG['LEARNING_RATE'], weight_decay=0.05)
        criterion = nn.BCEWithLogitsLoss()
        
        best_fold_loss = float('inf')
        
        for epoch in range(1, CFG['EPOCHS'] + 1):
            model.train()
            for views, labels in tqdm(train_loader, desc=f"Fold {fold+1} Ep {epoch}"):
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
            
            # 리스트를 넘파이 배열로 변환 (에러 해결 핵심)
            v_probs = np.array(v_probs)
            v_labels = np.array(v_labels)
            
            p = np.clip(v_probs, 1e-15, 1 - 1e-15)
            logloss = -np.mean(v_labels * np.log(p) + (1 - v_labels) * np.log(1 - p))
            
            if logloss < best_fold_loss:
                best_fold_loss = logloss
                torch.save(model.state_dict(), f'./models/best_model_fold{fold+1}.pth')
                print(f"  >>> Best LogLoss: {best_fold_loss:.4f}")
        
        fold_results.append(best_fold_loss)

    print(f"\n📊 K-Fold 평균 Val Loss: {np.mean(fold_results):.4f}")

    # --- 앙상블 추론 단계 ---
    print("\n🎯 5-Fold 앙상블 추론 시작...")
    test_loader = DataLoader(MultiViewDataset(test_df, test_transform), batch_size=CFG['BATCH_SIZE'])
    final_probs = np.zeros(len(test_df))
    
    for fold in range(CFG['N_FOLDS']):
        model.load_state_dict(torch.load(f'./models/best_model_fold{fold+1}.pth'))
        model.eval()
        fold_probs = []
        with torch.no_grad():
            for views in tqdm(test_loader, desc=f"Predicting Fold {fold+1}"):
                views = [v.to(device) for v in views]
                # TTA (Test Time Augmentation) 적용
                p1 = torch.sigmoid(model(views).view(-1)).cpu().numpy()
                p2 = torch.sigmoid(model([torch.flip(v, [3]) for v in views]).view(-1)).cpu().numpy()
                fold_probs.extend((p1 + p2) / 2)
        final_probs += np.array(fold_probs) / CFG['N_FOLDS']

    submission = pd.DataFrame({'id': test_df['id'], 'unstable_prob': final_probs, 'stable_prob': 1 - final_probs})
    submission.to_csv('submission_v7_kfold.csv', index=False)
    print("✅ 모든 과정 완료! submission_v7_kfold.csv 확인 바랍니다.")