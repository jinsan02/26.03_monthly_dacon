import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from tqdm.auto import tqdm
from sklearn.model_selection import StratifiedKFold

# ==========================================
# 1. 설정 (v1의 성공 공식 + K-Fold 반영)
# ==========================================
CFG = {
    'IMG_SIZE': 224,
    'EPOCHS': 12,           # Fold별 학습 횟수
    'LEARNING_RATE': 1e-4,  # v1에서 검증된 학습률 유지
    'BATCH_SIZE': 16,       
    'SEED': 42,
    'N_FOLDS': 5            # 5-Fold 교차 검증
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
# 2. 전처리 및 데이터 증강 (v1 방식 유지)
# ==========================================
train_transform = transforms.Compose([
    transforms.Resize((CFG['IMG_SIZE'], CFG['IMG_SIZE'])),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((CFG['IMG_SIZE'], CFG['IMG_SIZE'])),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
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
        # 경로 자동 탐색 (train/dev/test)
        f_type = "train" if "TRAIN" in sid else ("dev" if "DEV" in sid else "test")
        path = f"./data/{f_type}/{sid}"
        
        front = Image.open(os.path.join(path, "front.png")).convert("RGB")
        top = Image.open(os.path.join(path, "top.png")).convert("RGB")
        
        if self.transform:
            front = self.transform(front); top = self.transform(top)
            
        if "label" not in row: return [front, top]
        return [front, top], self.label_map[row['label']]

# ==========================================
# 3. 모델 정의 (ResNet50 업그레이드)
# ==========================================
class MultiViewResNet50(nn.Module):
    def __init__(self):
        super().__init__()
        # v1보다 용량이 큰 ResNet50으로 체급 업그레이드
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # 2048(front) + 2048(top) = 4096차원 특징 결합
        self.classifier = nn.Sequential(
            nn.Linear(2048 * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 1)
        )

    def forward(self, views):
        f1 = self.feature_extractor(views[0]).view(views[0].size(0), -1)
        f2 = self.feature_extractor(views[1]).view(views[1].size(0), -1)
        return self.classifier(torch.cat((f1, f2), dim=1))

# ==========================================
# 4. K-Fold 학습 루프
# ==========================================
if __name__ == '__main__':
    train_orig = pd.read_csv('./data/train.csv')
    test_df = pd.read_csv('./data/sample_submission.csv')
    
    skf = StratifiedKFold(n_splits=CFG['N_FOLDS'], shuffle=True, random_state=CFG['SEED'])
    if not os.path.exists('./models'): os.makedirs('./models')

    fold_results = []
    
    for fold, (t_idx, v_idx) in enumerate(skf.split(train_orig, train_orig['label'])):
        print(f"\n# 📂 Fold {fold+1}/{CFG['N_FOLDS']} 시작")
        
        train_loader = DataLoader(MultiViewDataset(train_orig.iloc[t_idx], train_transform), batch_size=CFG['BATCH_SIZE'], shuffle=True)
        val_loader = DataLoader(MultiViewDataset(train_orig.iloc[v_idx], test_transform), batch_size=CFG['BATCH_SIZE'])
        
        model = MultiViewResNet50().to(device)
        optimizer = optim.Adam(model.parameters(), lr=CFG['LEARNING_RATE'])
        criterion = nn.BCEWithLogitsLoss()
        
        best_fold_loss = float('inf')
        for epoch in range(1, CFG['EPOCHS'] + 1):
            model.train()
            for views, labels in tqdm(train_loader, desc=f"Fold {fold+1} Ep {epoch}"):
                views = [v.to(device) for v in views]; labels = labels.to(device).float()
                
                # Label Smoothing (0.05 ~ 0.95) 적용하여 과적합 방지
                smooth_labels = labels * 0.9 + 0.05
                
                optimizer.zero_grad()
                loss = criterion(model(views).view(-1), smooth_labels)
                loss.backward(); optimizer.step()

            model.eval()
            v_probs, v_labels = [], []
            with torch.no_grad():
                for views, labels in val_loader:
                    views = [v.to(device) for v in views]
                    v_probs.extend(torch.sigmoid(model(views).view(-1)).cpu().numpy())
                    v_labels.extend(labels.numpy())
            
            v_probs = np.array(v_probs)
            v_labels = np.array(v_labels)
            
            # LogLoss 계산 및 Clipping 방어
            p = np.clip(v_probs, 1e-15, 1 - 1e-15)
            logloss = -np.mean(v_labels * np.log(p) + (1 - v_labels) * np.log(1 - p))
            
            if logloss < best_fold_loss:
                best_fold_loss = logloss
                torch.save(model.state_dict(), f'./models/best_resnet_fold{fold+1}.pth')
                print(f"  >>> New Best Loss: {best_fold_loss:.4f}")
        
        fold_results.append(best_fold_loss)

    print(f"\n📊 K-Fold 평균 Val Loss: {np.mean(fold_results):.4f}")

    # ==========================================
    # 5. 앙상블 추론 (Inference)
    # ==========================================
    print("\n🎯 5-Fold 앙상블 추론 시작...")
    test_loader = DataLoader(MultiViewDataset(test_df, test_transform), batch_size=CFG['BATCH_SIZE'])
    final_probs = np.zeros(len(test_df))
    
    for fold in range(CFG['N_FOLDS']):
        model.load_state_dict(torch.load(f'./models/best_resnet_fold{fold+1}.pth'))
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

    # 최종 결과 Clipping (안전장치)
    final_probs = np.clip(final_probs, 0.01, 0.99)
    
    submission = pd.DataFrame({'id': test_df['id'], 'unstable_prob': final_probs, 'stable_prob': 1 - final_probs})
    submission.to_csv('submission_v8.csv', index=False)
    print("✅ 최종 제출 파일 'submission_v8.csv' 생성이 완료되었습니다!")