import os
import gc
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
from torch.cuda.amp import autocast, GradScaler

# ==========================================
# 1. 설정 (v25: Balance Combination)
# ==========================================
CFG = {
    'IMG_SIZE': 288,         # 밸런스 추천치
    'EPOCHS': 15,            
    'LEARNING_RATE': 3e-5,   
    'SWA_START_EPOCH': 10,   
    'SWA_LR': 1e-5,          
    'BATCH_SIZE': 6,         # 밸런스 추천치 (8GB VRAM 최적)
    'SEED': 42,
    'N_FOLDS': 5,
    'ACCUMULATION_STEPS': 1,  # BATCH 6이므로 축적 없이 바로 업데이트 가능
    'RESUME_TRAINING': True,
    'CHECKPOINT_DIR': './checkpoints',
    'CHECKPOINT_EVERY': 5,
    'NUM_WORKERS': 2,
    'PIN_MEMORY': True,
    'PERSISTENT_WORKERS': True,
    'PREFETCH_FACTOR': 2
}

def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = False # Swin-V2 속도를 위해 False
    torch.backends.cudnn.benchmark = True      # 해상도 고정 시 속도 향상
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(CFG['SEED'])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

def build_dataloader(dataset, batch_size, shuffle):
    loader_kwargs = {
        'batch_size': batch_size,
        'shuffle': shuffle,
        'num_workers': CFG['NUM_WORKERS'],
        'pin_memory': CFG['PIN_MEMORY'],
    }
    if CFG['NUM_WORKERS'] > 0:
        loader_kwargs['persistent_workers'] = CFG['PERSISTENT_WORKERS']
        loader_kwargs['prefetch_factor'] = CFG['PREFETCH_FACTOR']
    return DataLoader(dataset, **loader_kwargs)

# ==========================================
# 2. 데이터셋 (경로 버그 수정 완료)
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
        
        # ID 패턴에 따른 자동 경로 할당
        if sid.startswith("DEV"):
            path = f"./data/dev/{sid}"
            img_name = "front.png"
        elif sid.startswith("TRAIN"):
            path = f"./data/train/{sid}"
            img_name = row.get('img_path', 'front.png')
        else: # TEST
            path = f"./data/test/{sid}"
            img_name = "front.png"
        
        front = Image.open(os.path.join(path, img_name)).convert("RGB")
        top = Image.open(os.path.join(path, "top.png")).convert("RGB")
        
        if self.transform:
            front = self.transform(front)
            top = self.transform(top)
        
        if "label" not in row: return [front, top]
        return [front, top], self.label_map[row['label']]

# ==========================================
# 3. 모델 정의 (v22 Hybrid Architecture)
# ==========================================

class MultiViewHybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Backbone 1: CNN (ConvNeXt-Small)
        self.cnn_features = models.convnext_small(weights=models.ConvNeXt_Small_Weights.DEFAULT).features
        # Backbone 2: Transformer (Swin Transformer V2-Small)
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
# 4. 학습 루프 (AMP 적용)
# ==========================================
if __name__ == '__main__':
    checkpoint_dir = os.path.join(BASE_DIR, CFG['CHECKPOINT_DIR'])
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    cleanup_memory()

    train_df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'train_v10_augmented.csv'))
    dev_df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'dev.csv'))
    dev_df['img_path'] = 'front.png'
    total_df = pd.concat([train_df, dev_df], axis=0).reset_index(drop=True)
    test_df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'sample_submission.csv'))
    
    skf = StratifiedKFold(n_splits=CFG['N_FOLDS'], shuffle=True, random_state=CFG['SEED'])
    use_swa = CFG['SWA_START_EPOCH'] <= CFG['EPOCHS']
    if not use_swa:
        print(f"⚠️ SWA 비활성화: EPOCHS({CFG['EPOCHS']}) < SWA_START_EPOCH({CFG['SWA_START_EPOCH']})")

    train_transform = transforms.Compose([
        transforms.Resize((CFG['IMG_SIZE'], CFG['IMG_SIZE'])),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    for fold, (t_idx, v_idx) in enumerate(skf.split(total_df, total_df['label'])):
        print(f"\n# Fold {fold+1} 시작 ({CFG['IMG_SIZE']} Res / Batch {CFG['BATCH_SIZE']})")
        cleanup_memory()
        model_path = os.path.join(MODELS_DIR, f"v25_hybrid_{CFG['IMG_SIZE']}_fold{fold+1}.pth")
        checkpoint_path = os.path.join(checkpoint_dir, f"v25_fold{fold+1}_latest.pth")
        fold_done_path = os.path.join(checkpoint_dir, f"v25_fold{fold+1}_done.txt")

        if CFG['RESUME_TRAINING'] and os.path.exists(model_path) and os.path.exists(fold_done_path):
            print(f"⏭️ Fold {fold+1}는 이미 완료되어 건너뜁니다.")
            continue

        train_loader = build_dataloader(MultiViewDataset(total_df.iloc[t_idx], train_transform), CFG['BATCH_SIZE'], True)
        
        model = MultiViewHybridModel().to(device)
        optimizer = optim.AdamW(model.parameters(), lr=CFG['LEARNING_RATE'])
        criterion = nn.BCEWithLogitsLoss()
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(optimizer, swa_lr=CFG['SWA_LR'])
        scaler = GradScaler() # fold별 AMP 스케일러
        start_epoch = 1

        if CFG['RESUME_TRAINING'] and os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
            if checkpoint.get('swa_model_state_dict') is not None:
                swa_model.load_state_dict(checkpoint['swa_model_state_dict'])
            if checkpoint.get('swa_scheduler_state_dict') is not None:
                swa_scheduler.load_state_dict(checkpoint['swa_scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            print(f"🔁 Fold {fold+1} 체크포인트 로드 완료: epoch {checkpoint['epoch']} -> {start_epoch}부터 재개")
        
        for epoch in range(start_epoch, CFG['EPOCHS'] + 1):
            model.train()
            for views, labels in tqdm(train_loader, desc=f"Ep {epoch}"):
                v = [img.to(device, non_blocking=CFG['PIN_MEMORY']) for img in views]
                labels = labels.to(device, non_blocking=CFG['PIN_MEMORY']).float()
                
                optimizer.zero_grad(set_to_none=True)
                with autocast(): # 혼합 정밀도 연산
                    out = model(v).view(-1)
                    loss = criterion(out, labels)
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            if use_swa and epoch >= CFG['SWA_START_EPOCH']:
                swa_model.update_parameters(model)
                swa_scheduler.step()

            should_save_checkpoint = (epoch % CFG['CHECKPOINT_EVERY'] == 0) or (epoch == CFG['EPOCHS'])
            if should_save_checkpoint:
                os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
                torch.save({
                    'fold': fold + 1,
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scaler_state_dict': scaler.state_dict(),
                    'swa_model_state_dict': swa_model.state_dict() if use_swa else None,
                    'swa_scheduler_state_dict': swa_scheduler.state_dict() if use_swa else None,
                    'cfg': CFG,
                }, checkpoint_path)

        if use_swa:
            update_bn(train_loader, swa_model, device=device)
            state_dict_to_save = swa_model.state_dict()
        else:
            state_dict_to_save = model.state_dict()

        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        torch.save(state_dict_to_save, model_path)
        with open(fold_done_path, 'w', encoding='utf-8') as done_file:
            done_file.write(str(CFG['EPOCHS']))
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
        del train_loader, model, optimizer, criterion, swa_model, swa_scheduler, scaler, state_dict_to_save
        cleanup_memory()

    # ==========================================
    # 5. 4-TTA 추론 (최고점 도약용)
    # ==========================================
    def get_4_tta_transforms(img_size):
        norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        return [
            transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(), norm]),
            transforms.Compose([transforms.Resize((img_size, img_size)), transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor(), norm]),
            transforms.Compose([transforms.Resize((img_size, img_size)), transforms.RandomVerticalFlip(p=1.0), transforms.ToTensor(), norm]),
            transforms.Compose([transforms.Resize((320, 320)), transforms.CenterCrop(img_size), transforms.ToTensor(), norm]),
        ]

    tta_transforms = get_4_tta_transforms(CFG['IMG_SIZE'])
    final_probs = np.zeros(len(test_df))
    
    for fold in range(CFG['N_FOLDS']):
        cleanup_memory()
        if use_swa:
            infer_model = AveragedModel(MultiViewHybridModel()).to(device)
        else:
            infer_model = MultiViewHybridModel().to(device)
        model_path = os.path.join(MODELS_DIR, f"v25_hybrid_{CFG['IMG_SIZE']}_fold{fold+1}.pth")
        infer_model.load_state_dict(torch.load(model_path, map_location=device))
        infer_model.eval()
        
        fold_probs = np.zeros(len(test_df))
        with torch.no_grad():
            for tta_tf in tta_transforms:
                test_loader = build_dataloader(MultiViewDataset(test_df, transform=tta_tf), CFG['BATCH_SIZE'], False)
                batch_probs = []
                for views in test_loader:
                    v = [img.to(device, non_blocking=CFG['PIN_MEMORY']) for img in views]
                    batch_probs.extend(torch.sigmoid(infer_model(v).view(-1)).cpu().numpy())
                fold_probs += np.array(batch_probs) / len(tta_transforms)
        final_probs += fold_probs / CFG['N_FOLDS']
        del infer_model, fold_probs
        cleanup_memory()

    submission = pd.DataFrame({
        'id': test_df['id'], 
        'unstable_prob': np.clip(final_probs, 0.0001, 0.9999), 
        'stable_prob': 1 - np.clip(final_probs, 0.0001, 0.9999)
    })
    submission_path = f"submission_v25_{CFG['IMG_SIZE']}_balance_hybrid.csv"
    submission.to_csv(os.path.join(BASE_DIR, submission_path), index=False)
    print(f"✅ v25 학습 및 추론 완료! ({submission_path})")