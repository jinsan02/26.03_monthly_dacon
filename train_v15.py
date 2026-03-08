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
# SWA 관련 유틸리티
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn

# ==========================================
# 1. 설정 (v15: Model Scaling Up - Small + SWA)
# ==========================================
CFG = {
    'IMG_SIZE': 224,
    'EPOCHS': 15,            
    'LEARNING_RATE': 4e-5,   # Small 모델은 더 섬세한 학습이 필요하여 약간 낮춤
    'SWA_START_EPOCH': 10,   # 10에폭 이후부터 가중치 평균 시작
    'SWA_LR': 1e-5,          
    'BATCH_SIZE': 16,        # Tiny보다 무거우므로 12로 하향 (OOM 방지)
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
    transforms.RandAugment(num_ops=2, magnitude=9),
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
# 3. 데이터셋 및 모델 (ConvNeXt-Small)
# ==========================================
class MultiViewDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform
        self.label_map = {'stable': 0, 'unstable': 1}
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]; sid = str(row['id'])
        if "TRAIN" in sid:
            path = f"./data/train/{sid}"
            img_name = row.get('img_path', 'front.png')
        elif "DEV" in sid:
            path = f"./data/dev/{sid}"
            img_name = "front.png"
        else:
            path = f"./data/test/{sid}"; img_name = "front.png"
        
        front = Image.open(os.path.join(path, img_name)).convert("RGB")
        top = Image.open(os.path.join(path, "top.png")).convert("RGB")
        
        if self.transform:
            front = self.transform(front)
            top = self.transform(top)
        
        if "label" not in row: return [front, top]
        return [front, top], self.label_map[row['label']]

class MultiViewConvNeXtSmall(nn.Module):
    def __init__(self):
        super().__init__()
        # Tiny(28M)에서 Small(50M)로 파라미터 수 및 깊이 상향
        self.backbone = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT)
        self.feature_extractor = self.backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        # Small 모델도 최종 특징 맵 채널은 768입니다.
        self.classifier = nn.Sequential(
            nn.Linear(768 * 2, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1)
        )
    def forward(self, views):
        f1 = self.avgpool(self.feature_extractor(views[0])).view(views[0].size(0), -1)
        f2 = self.avgpool(self.feature_extractor(views[1])).view(views[1].size(0), -1)
        return self.classifier(torch.cat((f1, f2), dim=1))

# ==========================================
# 4. K-Fold SWA 학습 루프
# ==========================================
if __name__ == '__main__':
    train_df = pd.read_csv('./data/train_v10_augmented.csv')
    dev_df = pd.read_csv('./data/dev.csv')
    dev_df['img_path'] = 'front.png'
    total_df = pd.concat([train_df, dev_df], axis=0).reset_index(drop=True)
    test_df = pd.read_csv('./data/sample_submission.csv')
    
    skf = StratifiedKFold(n_splits=CFG['N_FOLDS'], shuffle=True, random_state=CFG['SEED'])
    if not os.path.exists('./models'): os.makedirs('./models')
    
    fold_results = []

    for fold, (t_idx, v_idx) in enumerate(skf.split(total_df, total_df['label'])):
        print(f"\n# 📂 Fold {fold+1}/{CFG['N_FOLDS']} 시작")
        train_loader = DataLoader(MultiViewDataset(total_df.iloc[t_idx], train_transform), batch_size=CFG['BATCH_SIZE'], shuffle=True)
        val_loader = DataLoader(MultiViewDataset(total_df.iloc[v_idx], test_transform), batch_size=CFG['BATCH_SIZE'])
        
        model = MultiViewConvNeXtSmall().to(device)
        optimizer = optim.AdamW(model.parameters(), lr=CFG['LEARNING_RATE'])
        criterion = nn.BCEWithLogitsLoss()
        
        # SWA 모델 및 스케줄러
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=CFG['SWA_LR'])
        
        best_val_loss = float('inf')
        
        for epoch in range(1, CFG['EPOCHS'] + 1):
            model.train()
            train_loss = 0
            for views, labels in tqdm(train_loader, desc=f"Fold {fold+1} Ep {epoch}"):
                v1, v2 = views[0].to(device), views[1].to(device)
                labels = labels.to(device).float()
                
                v1, v2, y_a, y_b, lam = mixup_data(v1, v2, labels, CFG['MIXUP_ALPHA'])
                
                optimizer.zero_grad()
                out = model([v1, v2]).view(-1)
                loss = lam * criterion(out, y_a) + (1 - lam) * criterion(out, y_b)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            # 매 에폭 검증 (Best 모델 저장용)
            model.eval()
            v_probs, v_labels = [], []
            with torch.no_grad():
                for views, labels in val_loader:
                    v_p = torch.sigmoid(model([v.to(device) for v in views]).view(-1))
                    v_probs.extend(v_p.cpu().numpy())
                    v_labels.extend(labels.numpy())
            
            p = np.clip(v_probs, 1e-15, 1 - 1e-15)
            logloss = -np.mean(np.array(v_labels) * np.log(p) + (1 - np.array(v_labels)) * np.log(1 - p))
            
            if logloss < best_val_loss:
                best_val_loss = logloss
                torch.save(model.state_dict(), f'./models/v15_best_fold{fold+1}.pth')
                print(f"  >>> Best Model Updated! (Loss: {best_val_loss:.4f})")

            # SWA 업데이트
            if epoch >= CFG['SWA_START_EPOCH']:
                swa_model.update_parameters(model)
                swa_scheduler.step()

        # Fold 학습 종료 후 SWA 모델 BatchNorm 업데이트 및 저장
        update_bn(train_loader, swa_model, device=device)
        
        # SWA 모델 최종 성능 확인
        swa_model.eval()
        v_probs_swa = []
        with torch.no_grad():
            for views, labels in val_loader:
                v_p = torch.sigmoid(swa_model([v.to(device) for v in views]).view(-1))
                v_probs_swa.extend(v_p.cpu().numpy())
        
        p_swa = np.clip(v_probs_swa, 1e-15, 1 - 1e-15)
        swa_logloss = -np.mean(np.array(v_labels) * np.log(p_swa) + (1 - np.array(v_labels)) * np.log(1 - p_swa))
        fold_results.append(swa_logloss)
        
        torch.save(swa_model.state_dict(), f'./models/v15_swa_fold{fold+1}.pth')
        print(f"  >>> Fold {fold+1} SWA Final Loss: {swa_logloss:.4f}")

    print(f"\n📊 [v15 결과] K-Fold 평균 SWA Val Loss: {np.mean(fold_results):.4f}")

    # ==========================================
    # 5. 추론 (SWA 모델 기반 5-Fold 앙상블 + TTA)
    # ==========================================
    print("\n🎯 v15 SWA 앙상블 추론 시작...")
    test_loader = DataLoader(MultiViewDataset(test_df, test_transform), batch_size=CFG['BATCH_SIZE'])
    final_probs = np.zeros(len(test_df))
    
    for fold in range(CFG['N_FOLDS']):
        # 구조 재정의 후 SWA 가중치 로드
        base_model = MultiViewConvNeXtSmall().to(device)
        swa_model = AveragedModel(base_model)
        swa_model.load_state_dict(torch.load(f'./models/v15_swa_fold{fold+1}.pth'))
        swa_model.eval()
        
        fold_probs = []
        with torch.no_grad():
            for views in tqdm(test_loader, desc=f"Predicting Fold {fold+1}"):
                views = [v.to(device) for v in views]
                # TTA: 원본 + 좌우 반전 평균
                p1 = torch.sigmoid(swa_model(views).view(-1)).cpu().numpy()
                p2 = torch.sigmoid(swa_model([torch.flip(v, [3]) for v in views]).view(-1)).cpu().numpy()
                fold_probs.extend((p1 + p2) / 2)
        
        final_probs += np.array(fold_probs) / CFG['N_FOLDS']

    # 6. 결과 저장
    submission = pd.DataFrame({
        'id': test_df['id'], 
        'unstable_prob': np.clip(final_probs, 0.003, 0.997), 
        'stable_prob': 1 - np.clip(final_probs, 0.003, 0.997)
    })
    submission.to_csv('submission_v15_small_swa.csv', index=False)
    print("✅ 완료! submission_v15_small_swa.csv를 확인하세요.")