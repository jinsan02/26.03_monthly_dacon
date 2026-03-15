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
# 1. 설정 (v24: Hybrid + Extreme TTA)
# ==========================================
CFG = {
    'IMG_SIZE': 224,
    'EPOCHS': 15,            
    'LEARNING_RATE': 3e-5,   
    'SWA_START_EPOCH': 10,   
    'SWA_LR': 1e-5,          
    'BATCH_SIZE': 4,         
    'SEED': 42,
    'N_FOLDS': 5,
    'MIXUP_ALPHA': 0.0       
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
# 2. 데이터 증강 및 TTA 정의
# ==========================================
train_transform = transforms.Compose([
    transforms.Resize((CFG['IMG_SIZE'], CFG['IMG_SIZE'])),
    transforms.RandAugment(num_ops=2, magnitude=9),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 기본 테스트 변환
test_transform = transforms.Compose([
    transforms.Resize((CFG['IMG_SIZE'], CFG['IMG_SIZE'])),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# TTA용 변환 리스트 (10가지 시각)
def get_tta_transforms(img_size):
    return [
        # 1. 원본
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
        # 2. 좌우 반전
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
        # 3. 밝기 조절 (밝게)
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ColorJitter(brightness=0.2), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
        # 4. 밝기 조절 (어둡게)
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ColorJitter(brightness=-0.2), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
        # 5~9. Five Crop (네 모서리 + 중앙)
        transforms.Compose([transforms.Resize((256, 256)), transforms.CenterCrop(img_size), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
        transforms.Compose([transforms.Resize((256, 256)), transforms.FiveCrop(img_size), transforms.Lambda(lambda crops: transforms.ToTensor()(crops[0])), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
        transforms.Compose([transforms.Resize((256, 256)), transforms.FiveCrop(img_size), transforms.Lambda(lambda crops: transforms.ToTensor()(crops[1])), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
        transforms.Compose([transforms.Resize((256, 256)), transforms.FiveCrop(img_size), transforms.Lambda(lambda crops: transforms.ToTensor()(crops[2])), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
        transforms.Compose([transforms.Resize((256, 256)), transforms.FiveCrop(img_size), transforms.Lambda(lambda crops: transforms.ToTensor()(crops[3])), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
        # 10. 미세 회전
        transforms.Compose([transforms.Resize((img_size, img_size)), transforms.RandomRotation(degrees=5), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
    ]

# ==========================================
# 3. 모델 정의 (v22 Hybrid 계승)
# ==========================================
class MultiViewHybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_backbone = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT)
        self.cnn_features = self.cnn_backbone.features
        self.swin_backbone = models.swin_v2_s(weights=models.Swin_V2_S_Weights.DEFAULT)
        self.swin_features = self.swin_backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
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
        c_f1 = self.avgpool(self.cnn_features(v1)).view(v1.size(0), -1)
        c_f2 = self.avgpool(self.cnn_features(v2)).view(v2.size(0), -1)
        s_f1 = self.swin_features(v1).permute(0, 3, 1, 2)
        s_f1 = self.avgpool(s_f1).view(v1.size(0), -1)
        s_f2 = self.swin_features(v2).permute(0, 3, 1, 2)
        s_f2 = self.avgpool(s_f2).view(v2.size(0), -1)
        combined = torch.cat((c_f1, c_f2, s_f1, s_f2), dim=1)
        return self.classifier(combined)

# [MultiViewDataset 클래스 정의 생략 - 기존 v21/v22와 동일]
class MultiViewDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform
        self.label_map = {'stable': 0, 'unstable': 1}
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]; sid = str(row['id'])
        if "TRAIN" in sid: path = f"./data/train/{sid}"; img_name = row.get('img_path', 'front.png')
        elif "DEV" in sid: path = f"./data/dev/{sid}"; img_name = "front.png"
        else: path = f"./data/test/{sid}"; img_name = "front.png"
        front = Image.open(os.path.join(path, img_name)).convert("RGB")
        top = Image.open(os.path.join(path, "top.png")).convert("RGB")
        if self.transform: front = self.transform(front); top = self.transform(top)
        if "label" not in row: return [front, top]
        return [front, top], self.label_map[row['label']]

# ==========================================
# 4. 메인 학습 루프 (SWA 포함)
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
        print(f"\n# 📂 Fold {fold+1}/{CFG['N_FOLDS']} 시작")
        train_loader = DataLoader(MultiViewDataset(total_df.iloc[t_idx], train_transform), batch_size=CFG['BATCH_SIZE'], shuffle=True)
        model = MultiViewHybridModel().to(device)
        optimizer = optim.AdamW(model.parameters(), lr=CFG['LEARNING_RATE'])
        criterion = nn.BCEWithLogitsLoss()
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=CFG['SWA_LR'])
        
        for epoch in range(1, CFG['EPOCHS'] + 1):
            model.train()
            for views, labels in tqdm(train_loader, desc=f"Ep {epoch}"):
                v1, v2 = views[0].to(device), views[1].to(device); labels = labels.to(device).float()
                optimizer.zero_grad(); out = model([v1, v2]).view(-1)
                loss = criterion(out, labels); loss.backward(); optimizer.step()
            if epoch >= CFG['SWA_START_EPOCH']:
                swa_model.update_parameters(model); swa_scheduler.step()

        update_bn(train_loader, swa_model, device=device)
        torch.save(swa_model.state_dict(), f'./models/v24_hybrid_fold{fold+1}.pth')

    # ==========================================
    # 5. 10-TTA 추론 (필살기)
    # ==========================================
    print("\n🎯 v24: 10-TTA 추론 시작...")
    tta_transforms = get_tta_transforms(CFG['IMG_SIZE'])
    final_probs = np.zeros(len(test_df))
    
    for fold in range(CFG['N_FOLDS']):
        base_model = MultiViewHybridModel().to(device)
        swa_model = AveragedModel(base_model)
        swa_model.load_state_dict(torch.load(f'./models/v24_hybrid_fold{fold+1}.pth'))
        swa_model.eval()
        
        fold_probs = np.zeros(len(test_df))
        with torch.no_grad():
            for t_idx, tta_tf in enumerate(tta_transforms):
                test_dataset = MultiViewDataset(test_df, transform=tta_tf)
                test_loader = DataLoader(test_dataset, batch_size=CFG['BATCH_SIZE'], shuffle=False)
                
                batch_probs = []
                for views in tqdm(test_loader, desc=f"Fold {fold+1} - TTA {t_idx+1}/10"):
                    views = [v.to(device) for v in views]
                    prob = torch.sigmoid(swa_model(views).view(-1)).cpu().numpy()
                    batch_probs.extend(prob)
                fold_probs += np.array(batch_probs) / len(tta_transforms)
        
        final_probs += fold_probs / CFG['N_FOLDS']

    # 1등(0.007) 탈환을 위한 극한의 클리핑 적용
    submission = pd.DataFrame({
        'id': test_df['id'], 
        'unstable_prob': np.clip(final_probs, 0.0001, 0.9999), 
        'stable_prob': 1 - np.clip(final_probs, 0.0001, 0.9999)
    })
    submission.to_csv('submission_v24_hybrid_10tta.csv', index=False)
    print("✅ 완료! submission_v24_hybrid_10tta.csv를 제출해 보세요.")