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
# SWA 유틸리티
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn

# ==========================================
# 1. 설정 (v22: Hybrid Architecture)
# ==========================================
CFG = {
    'IMG_SIZE': 224,
    'EPOCHS': 15,            
    'LEARNING_RATE': 3e-5,   # 모델이 복잡해졌으므로 더 낮은 학습률로 정밀하게 학습
    'SWA_START_EPOCH': 10,   
    'SWA_LR': 1e-5,          
    'BATCH_SIZE': 4,         # 거대 모델 2개를 동시에 쓰므로 OOM 방지를 위해 4로 하향
    'SEED': 42,
    'N_FOLDS': 5,
    'MIXUP_ALPHA': 0.0       # v17부터 유지해온 No Mixup 전략 계승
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
# 2. 데이터 증강 및 변환 (기존 v21 유지)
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

# ==========================================
# 3. 데이터셋 및 하이브리드 모델 정의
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
            front = self.transform(front); top = self.transform(top)
        
        if "label" not in row: return [front, top]
        return [front, top], self.label_map[row['label']]

class MultiViewHybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Backbone 1: CNN (ConvNeXt-Small)
        self.cnn_backbone = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT)
        self.cnn_features = self.cnn_backbone.features
        
        # Backbone 2: Transformer (Swin Transformer V2-Small)
        self.swin_backbone = models.swin_v2_s(weights=models.Swin_V2_S_Weights.DEFAULT)
        self.swin_features = self.swin_backbone.features
        
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
        # CNN 특징(768) + Swin 특징(768) = 각 뷰당 1536, 총 2개 뷰 = 3072차원
        self.classifier = nn.Sequential(
            nn.Linear(768 * 4, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Linear(512, 1)
        )

    def forward(self, views):
        v1, v2 = views[0], views[1]
        
        # CNN 특징 추출
        c_f1 = self.avgpool(self.cnn_features(v1)).view(v1.size(0), -1)
        c_f2 = self.avgpool(self.cnn_features(v2)).view(v2.size(0), -1)
        
        # Swin 특징 추출 (Swin-V2 아웃풋은 [N, 7, 7, 768] 이므로 permute 필요)
        s_f1 = self.swin_features(v1).permute(0, 3, 1, 2)
        s_f1 = self.avgpool(s_f1).view(v1.size(0), -1)
        
        s_f2 = self.swin_features(v2).permute(0, 3, 1, 2)
        s_f2 = self.avgpool(s_f2).view(v2.size(0), -1)
        
        # 4개의 특징 벡터 결합
        combined = torch.cat((c_f1, c_f2, s_f1, s_f2), dim=1)
        return self.classifier(combined)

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
    
    for fold, (t_idx, v_idx) in enumerate(skf.split(total_df, total_df['label'])):
        print(f"\n# 📂 Fold {fold+1}/{CFG['N_FOLDS']} 시작 (v22: Hybrid Ensemble)")
        train_loader = DataLoader(MultiViewDataset(total_df.iloc[t_idx], train_transform), batch_size=CFG['BATCH_SIZE'], shuffle=True)
        val_loader = DataLoader(MultiViewDataset(total_df.iloc[v_idx], test_transform), batch_size=CFG['BATCH_SIZE'])
        
        model = MultiViewHybridModel().to(device)
        optimizer = optim.AdamW(model.parameters(), lr=CFG['LEARNING_RATE'])
        criterion = nn.BCEWithLogitsLoss()
        
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=CFG['SWA_LR'])
        
        for epoch in range(1, CFG['EPOCHS'] + 1):
            model.train()
            for views, labels in tqdm(train_loader, desc=f"Ep {epoch}"):
                v1, v2 = views[0].to(device), views[1].to(device)
                labels = labels.to(device).float()
                
                optimizer.zero_grad()
                out = model([v1, v2]).view(-1)
                loss = criterion(out, labels)
                loss.backward()
                optimizer.step()

            if epoch >= CFG['SWA_START_EPOCH']:
                swa_model.update_parameters(model)
                swa_scheduler.step()

        update_bn(train_loader, swa_model, device=device)
        torch.save(swa_model.state_dict(), f'./models/v22_hybrid_fold{fold+1}.pth')

    # ==========================================
    # 5. 추론 (High Confidence 0.0001 Clipping)
    # ==========================================
    print("\n🎯 v22 하이브리드 앙상블 추론 시작...")
    test_loader = DataLoader(MultiViewDataset(test_df, test_transform), batch_size=CFG['BATCH_SIZE'])
    final_probs = np.zeros(len(test_df))
    
    for fold in range(CFG['N_FOLDS']):
        base_model = MultiViewHybridModel().to(device)
        swa_model = AveragedModel(base_model)
        swa_model.load_state_dict(torch.load(f'./models/v22_hybrid_fold{fold+1}.pth'))
        swa_model.eval()
        
        fold_probs = []
        with torch.no_grad():
            for views in tqdm(test_loader, desc=f"Predicting Fold {fold+1}"):
                views = [v.to(device) for v in views]
                # TTA (기본 + 좌우 반전 평균)
                p1 = torch.sigmoid(swa_model(views).view(-1)).cpu().numpy()
                p2 = torch.sigmoid(swa_model([torch.flip(v, [3]) for v in views]).view(-1)).cpu().numpy()
                fold_probs.extend((p1 + p2) / 2)
        final_probs += np.array(fold_probs) / CFG['N_FOLDS']

    # 1등(0.007) 탈환을 위한 극공격형 클리핑 적용
    submission = pd.DataFrame({
        'id': test_df['id'], 
        'unstable_prob': np.clip(final_probs, 0.0001, 0.9999), 
        'stable_prob': 1 - np.clip(final_probs, 0.0001, 0.9999)
    })
    submission.to_csv('submission_v22_hybrid_ensemble.csv', index=False)
    print("✅ 완료! submission_v22_hybrid_ensemble.csv를 제출해 보세요.")