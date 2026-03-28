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
# 1. 설정 (v11: Domain Adaptation Strategy)
# ==========================================
CFG = {
    'IMG_SIZE': 224,
    'EPOCHS': 12,           
    'LEARNING_RATE': 1e-4,  # v1 성공 공식 유지
    'BATCH_SIZE': 16,       
    'SEED': 42,
    'N_FOLDS': 5,
    'MIXUP_ALPHA': 0.2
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
# 2. 데이터 증강 및 믹스업
# ==========================================
train_transform = transforms.Compose([
    transforms.Resize((CFG['IMG_SIZE'], CFG['IMG_SIZE'])),
    transforms.RandAugment(num_ops=2, magnitude=9), # 일반성 확보
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((CFG['IMG_SIZE'], CFG['IMG_SIZE'])),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def mixup_data(x1, x2, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
    index = torch.randperm(x1.size()[0]).to(device)
    mixed_x1 = lam * x1 + (1 - lam) * x1[index, :]
    mixed_x2 = lam * x2 + (1 - lam) * x2[index, :]
    y_a, y_b = y, y[index]
    return mixed_x1, mixed_x2, y_a, y_b, lam

# ==========================================
# 3. 데이터셋 및 모델 (ResNet50)
# ==========================================
class MultiViewDatasetV11(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform
        self.label_map = {'stable': 0, 'unstable': 1}

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sid = str(row['id'])
        
        # ID에 따라 train 또는 dev 폴더 자동 참조
        if "TRAIN" in sid:
            path = f"./data/train/{sid}"
            img_name = row.get('img_path', 'front.png') # 증강 프레임
        elif "DEV" in sid:
            path = f"./data/dev/{sid}"
            img_name = "front.png"
        else:
            path = f"./data/test/{sid}"
            img_name = "front.png"
        
        front = Image.open(os.path.join(path, img_name)).convert("RGB")
        top = Image.open(os.path.join(path, "top.png")).convert("RGB")
        
        if self.transform:
            front = self.transform(front); top = self.transform(top)
            
        if "label" not in row: return [front, top]
        return [front, top], self.label_map[row['label']]

class MultiViewResNet50(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(self.backbone.children())[:-1])
        self.classifier = nn.Sequential(
            nn.Linear(2048 * 2, 512), nn.ReLU(), nn.Dropout(0.5), nn.Linear(512, 1)
        )
    def forward(self, views):
        f1 = self.feature_extractor(views[0]).view(views[0].size(0), -1)
        f2 = self.feature_extractor(views[1]).view(views[1].size(0), -1)
        return self.classifier(torch.cat((f1, f2), dim=1))

# ==========================================
# 4. K-Fold 학습 및 앙상블 (출력 시스템 고정)
# ==========================================
if __name__ == '__main__':
    # 데이터 병합
    train_df = pd.read_csv('./data/train_v10_augmented.csv') # 3,000개
    dev_df = pd.read_csv('./data/dev.csv')                   # 100개
    dev_df['img_path'] = 'front.png'
    
    total_df = pd.concat([train_df, dev_df], axis=0).reset_index(drop=True) # 총 3,100개
    test_df = pd.read_csv('./data/sample_submission.csv')
    
    skf = StratifiedKFold(n_splits=CFG['N_FOLDS'], shuffle=True, random_state=CFG['SEED'])
    if not os.path.exists('./models'): os.makedirs('./models')
    fold_results = []

    for fold, (t_idx, v_idx) in enumerate(skf.split(total_df, total_df['label'])):
        print(f"\n# 📂 Fold {fold+1}/{CFG['N_FOLDS']} 시작 (Train: {len(t_idx)}개)")
        train_loader = DataLoader(MultiViewDatasetV11(total_df.iloc[t_idx], train_transform), batch_size=CFG['BATCH_SIZE'], shuffle=True)
        val_loader = DataLoader(MultiViewDatasetV11(total_df.iloc[v_idx], test_transform), batch_size=CFG['BATCH_SIZE'])
        
        model = MultiViewResNet50().to(device)
        optimizer = optim.Adam(model.parameters(), lr=CFG['LEARNING_RATE'])
        criterion = nn.BCEWithLogitsLoss()
        
        best_fold_loss = float('inf')
        for epoch in range(1, CFG['EPOCHS'] + 1):
            model.train()
            for views, labels in tqdm(train_loader, desc=f"Fold {fold+1} Ep {epoch}"):
                v1, v2 = views[0].to(device), views[1].to(device); labels = labels.to(device).float()
                v1, v2, y_a, y_b, lam = mixup_data(v1, v2, labels, CFG['MIXUP_ALPHA'])
                optimizer.zero_grad()
                out = model([v1, v2]).view(-1)
                loss = lam * criterion(out, y_a) + (1 - lam) * criterion(out, y_b)
                loss.backward(); optimizer.step()

            model.eval()
            v_probs, v_labels = [], []
            with torch.no_grad():
                for views, labels in val_loader:
                    v_p = torch.sigmoid(model([v.to(device) for v in views]).view(-1))
                    v_probs.extend(v_p.cpu().numpy()); v_labels.extend(labels.numpy())
            
            p = np.clip(v_probs, 1e-15, 1 - 1e-15)
            logloss = -np.mean(np.array(v_labels) * np.log(p) + (1 - np.array(v_labels)) * np.log(1 - p))
            
            if logloss < best_fold_loss:
                best_fold_loss = logloss
                torch.save(model.state_dict(), f'./models/best_model_v11_fold{fold+1}.pth')
                print(f"  >>> Best Model Updated! (Loss: {best_fold_loss:.4f})")
        
        fold_results.append(best_fold_loss)

    print(f"\n📊 [최종 결과] v11 K-Fold 평균 Val Loss (예상 점수): {np.mean(fold_results):.4f}")

    # --- 앙상블 추론 (TTA 적용) ---
    print("\n🎯 5-Fold 앙상블 추론 시작...")
    test_loader = DataLoader(MultiViewDatasetV11(test_df, test_transform), batch_size=CFG['BATCH_SIZE'])
    final_probs = np.zeros(len(test_df))
    for fold in range(CFG['N_FOLDS']):
        model.load_state_dict(torch.load(f'./models/best_model_v11_fold{fold+1}.pth'))
        model.eval()
        fold_probs = []
        with torch.no_grad():
            for views in tqdm(test_loader, desc=f"Predicting Fold {fold+1}"):
                views = [v.to(device) for v in views]
                p1 = torch.sigmoid(model(views).view(-1)).cpu().numpy()
                p2 = torch.sigmoid(model([torch.flip(v, [3]) for v in views]).view(-1)).cpu().numpy()
                fold_probs.extend((p1 + p2) / 2)
        final_probs += np.array(fold_probs) / CFG['N_FOLDS']

    submission = pd.DataFrame({'id': test_df['id'], 'unstable_prob': np.clip(final_probs, 0.005, 0.995), 'stable_prob': 1 - np.clip(final_probs, 0.005, 0.995)})
    submission.to_csv('submission_v11.csv', index=False)
    print("✅ 모든 과정 완료! submission_v11.csv를 제출해 보세요.")