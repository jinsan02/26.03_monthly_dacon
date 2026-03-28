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
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn

# ==========================================
# 1. 설정 (v24: 384 Res + 4-TTA)
# ==========================================
CFG = {
    'IMG_SIZE': 288,         
    'EPOCHS': 15,            
    'LEARNING_RATE': 3e-5,   
    'SWA_START_EPOCH': 10,   
    'SWA_LR': 1e-5,          
    'BATCH_SIZE': 4,         # 384 해상도 유지 시 OOM 방지용
    'SEED': 42,
    'N_FOLDS': 5,
    'MIXUP_ALPHA': 0.0       
}

def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = False  # Swin Transformer에서 deterministic=True는 매우 느림
    torch.backends.cudnn.benchmark = True       # 입력 크기 고정 시 최적 커널 자동 선택
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(CFG['SEED'])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. 데이터셋 (DEV/TRAIN 경로 버그 수정 완료)
# ==========================================
class MultiViewDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform
        self.label_map = {'stable': 0, 'unstable': 1}
        
    def __len__(self): return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sid = str(row['id'])
        
        # 경로 버그 수정: ID 패턴에 따라 폴더 분기
        if sid.startswith("DEV"):
            path = f"./data/dev/{sid}"
            img_name = "front.png"
        elif sid.startswith("TRAIN"):
            path = f"./data/train/{sid}"
            img_name = row.get('img_path', 'front.png')
        else: # TEST
            path = f"./data/test/{sid}"
            img_name = "front.png"
        
        try:
            front = Image.open(os.path.join(path, img_name)).convert("RGB")
            top = Image.open(os.path.join(path, "top.png")).convert("RGB")
        except FileNotFoundError:
            # 예외 처리: 경로가 꼬였을 경우를 대비한 2차 체크
            path = path.replace("train", "dev") if "train" in path else path.replace("dev", "train")
            front = Image.open(os.path.join(path, img_name)).convert("RGB")
            top = Image.open(os.path.join(path, "top.png")).convert("RGB")
            
        if self.transform:
            front = self.transform(front)
            top = self.transform(top)
        
        if "label" not in row: return [front, top]
        return [front, top], self.label_map[row['label']]

# ==========================================
# 3. 4-TTA 정의 (가장 핵심적인 4가지 변환)
# ==========================================
def get_4_tta_transforms(img_size):
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return [
        # 1. 원본
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(), norm]),
        # 2. 좌우 반전
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor(), norm]),
        # 3. 상하 반전
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.RandomVerticalFlip(p=1.0), transforms.ToTensor(), norm]),
        # 4. 미세 회전 (5도)
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.RandomRotation(degrees=(5, 5)), transforms.ToTensor(), norm]),
    ]

# ==========================================
# 4. 하이브리드 모델 정의 (v22 계승)
# ==========================================
class MultiViewHybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_features = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT).features
        self.swin_features = models.swin_v2_s(weights=models.Swin_V2_S_Weights.DEFAULT).features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(768 * 4, 1024), nn.LayerNorm(1024), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(1024, 512), nn.GELU(), nn.Linear(512, 1)
        )

    def forward(self, views):
        v1, v2 = views[0], views[1]
        c_f = torch.cat([self.avgpool(self.cnn_features(v)).view(v.size(0), -1) for v in [v1, v2]], dim=1)
        s_f = torch.cat([self.avgpool(self.swin_features(v).permute(0, 3, 1, 2)).view(v.size(0), -1) for v in [v1, v2]], dim=1)
        return self.classifier(torch.cat((c_f, s_f), dim=1))

# ==========================================
# 5. 실행부
# ==========================================
if __name__ == '__main__':
    seed_everything(CFG['SEED'])
    
    train_df = pd.read_csv('./data/train_v10_augmented.csv')
    dev_df = pd.read_csv('./data/dev.csv')
    dev_df['img_path'] = 'front.png'
    total_df = pd.concat([train_df, dev_df], axis=0).reset_index(drop=True)
    test_df = pd.read_csv('./data/sample_submission.csv')
    
    skf = StratifiedKFold(n_splits=CFG['N_FOLDS'], shuffle=True, random_state=CFG['SEED'])
    
    train_transform = transforms.Compose([
        transforms.Resize((CFG['IMG_SIZE'], CFG['IMG_SIZE'])),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # [학습 루프]
    for fold, (t_idx, v_idx) in enumerate(skf.split(total_df, total_df['label'])):
        print(f"\n# 📂 Fold {fold+1} 시작 (384 Res)")
        train_loader = DataLoader(MultiViewDataset(total_df.iloc[t_idx], train_transform), batch_size=CFG['BATCH_SIZE'], shuffle=True, num_workers=4)
        
        model = MultiViewHybridModel().to(device)
        optimizer = optim.AdamW(model.parameters(), lr=CFG['LEARNING_RATE'])
        criterion = nn.BCEWithLogitsLoss()
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=CFG['SWA_LR'])
        scaler = torch.cuda.amp.GradScaler()
        
        for epoch in range(1, CFG['EPOCHS'] + 1):
            model.train()
            for views, labels in tqdm(train_loader, desc=f"Ep {epoch}"):
                v = [img.to(device) for img in views]; labels = labels.to(device).float()
                optimizer.zero_grad()
                with torch.cuda.amp.autocast():
                    out = model(v).view(-1)
                    loss = criterion(out, labels)
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            if epoch >= CFG['SWA_START_EPOCH']:
                swa_model.update_parameters(model); swa_scheduler.step()

        update_bn(train_loader, swa_model, device=device)
        torch.save(swa_model.state_dict(), f'./models/v24_384_fold{fold+1}.pth')

    # [추론] 4-TTA
    print("\n🎯 v24: 4-TTA 정밀 추론 시작 (384 Res)")
    tta_transforms = get_4_tta_transforms(CFG['IMG_SIZE'])
    final_probs = np.zeros(len(test_df))
    
    for fold in range(CFG['N_FOLDS']):
        swa_model = AveragedModel(MultiViewHybridModel()).to(device)
        swa_model.load_state_dict(torch.load(f'./models/v24_384_fold{fold+1}.pth'))
        swa_model.eval()
        
        fold_probs = np.zeros(len(test_df))
        with torch.no_grad():
            for t_idx, tta_tf in enumerate(tta_transforms):
                test_loader = DataLoader(MultiViewDataset(test_df, transform=tta_tf), batch_size=CFG['BATCH_SIZE'], shuffle=False)
                batch_probs = []
                for views in tqdm(test_loader, desc=f"Fold {fold+1} TTA {t_idx+1}/4"):
                    v = [img.to(device) for img in views]
                    batch_probs.extend(torch.sigmoid(swa_model(v).view(-1)).cpu().numpy())
                fold_probs += np.array(batch_probs) / len(tta_transforms)
        final_probs += fold_probs / CFG['N_FOLDS']

    # 최종 저장 (0.0001 클리핑)
    submission = pd.DataFrame({
        'id': test_df['id'], 
        'unstable_prob': np.clip(final_probs, 0.0001, 0.9999), 
        'stable_prob': 1 - np.clip(final_probs, 0.0001, 0.9999)
    })
    submission.to_csv('submission_v24_384_4tta.csv', index=False)
    print("✅ 완료! submission_v24_384_4tta.csv가 생성되었습니다.")