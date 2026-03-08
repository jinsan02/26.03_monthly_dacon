import os
import cv2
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
# 1. 설정 (ViT + Data Expansion)
# ==========================================
CFG = {
    'IMG_SIZE': 224,
    'EPOCHS': 30,           # 데이터가 2배가 되었으므로 충분히 학습
    'LEARNING_RATE': 5e-5,  # ViT는 낮은 LR이 생명입니다.
    'BATCH_SIZE': 16,
    'SEED': 42,
    'MODEL_NAME': 'vit_tiny_patch16_224'
}

def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

seed_everything(CFG['SEED'])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. 영상 프레임 추출 함수 (Data Mining)
# ==========================================
def prepare_video_augmentation(data_dir='./data/train'):
    train_df = pd.read_csv('./data/train.csv')
    new_rows = []
    
    print("🚀 시뮬레이션 영상에서 마지막 프레임(붕괴 상태) 추출 중...")
    for idx, row in tqdm(train_df.iterrows(), total=len(train_df)):
        sample_id = str(row['id'])
        video_path = os.path.join(data_dir, sample_id, 'simulation.mp4')
        aug_img_path = os.path.join(data_dir, sample_id, 'front_aug.png')
        
        # 이미 추출된 적이 없다면 추출 진행
        if not os.path.exists(aug_img_path) and os.path.exists(video_path):
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
            ret, frame = cap.read()
            if ret:
                cv2.imwrite(aug_img_path, frame)
            cap.release()
            
        if os.path.exists(aug_img_path):
            new_rows.append({'id': f"{sample_id}_aug", 'label': row['label']})
            
    aug_df = pd.DataFrame(new_rows)
    aug_df.to_csv('./data/train_augmented.csv', index=False)
    return aug_df

# ==========================================
# 3. 데이터셋 및 전처리
# ==========================================
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(CFG['IMG_SIZE'], scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((CFG['IMG_SIZE'], CFG['IMG_SIZE'])),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class MultiViewDataset(Dataset):
    def __init__(self, df, root_dir, transform=None, is_test=False):
        self.df = df
        self.root_dir = root_dir
        self.transform = transform
        self.is_test = is_test
        self.label_map = {'stable': 0, 'unstable': 1}

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sample_id = str(row['id'])
        
        # 영상 증강 데이터 경로 처리
        is_aug = "_aug" in sample_id
        actual_id = sample_id.replace("_aug", "") if is_aug else sample_id
        folder_path = os.path.join(self.root_dir, actual_id)
        
        front_file = "front_aug.png" if is_aug else "front.png"
        
        img_front = Image.open(os.path.join(folder_path, front_file)).convert("RGB")
        img_top = Image.open(os.path.join(folder_path, "top.png")).convert("RGB")
        
        if self.transform:
            img_front = self.transform(img_front)
            img_top = self.transform(img_top)
            
        if self.is_test: return [img_front, img_top]
        return [img_front, img_top], self.label_map[row['label']]

# ==========================================
# 4. 모델 정의 (Multi-View ViT)
# ==========================================

class MultiViewViT(nn.Module):
    def __init__(self, model_name=CFG['MODEL_NAME']):
        super(MultiViewViT, self).__init__()
        self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
        self.num_features = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.Linear(self.num_features * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 1)
        )

    def forward(self, views):
        f1 = self.backbone(views[0])
        f2 = self.backbone(views[1])
        return self.classifier(torch.cat((f1, f2), dim=1))

# ==========================================
# 5. 메인 실행 (학습 + 테스트)
# ==========================================
if __name__ == '__main__':
    # 1단계: 영상 증강 데이터 생성
    aug_df = prepare_video_augmentation()
    original_train_df = pd.read_csv('./data/train.csv')
    
    # Train = 원본 + 영상 증강 (2,000개)
    full_train_df = pd.concat([original_train_df, aug_df], ignore_index=True)
    val_df = pd.read_csv('./data/dev.csv')
    test_df = pd.read_csv('./data/sample_submission.csv')

    # 데이터로더
    train_loader = DataLoader(MultiViewDataset(full_train_df, './data/train', train_transform), batch_size=CFG['BATCH_SIZE'], shuffle=True)
    val_loader = DataLoader(MultiViewDataset(val_df, './data/dev', test_transform), batch_size=CFG['BATCH_SIZE'], shuffle=False)
    test_loader = DataLoader(MultiViewDataset(test_df, './data/test', test_transform, is_test=True), batch_size=CFG['BATCH_SIZE'], shuffle=False)

    # 모델 및 최적화
    model = MultiViewViT().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=CFG['LEARNING_RATE'], weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG['EPOCHS'])

    best_score = float('inf')
    if not os.path.exists('./models'): os.makedirs('./models')

    # --- 학습 루프 ---
    print("\n[Start Training v4 - ViT + Video Aug]")
    for epoch in range(1, CFG['EPOCHS'] + 1):
        model.train()
        train_loss = 0
        for views, labels in tqdm(train_loader, desc=f"Epoch {epoch}"):
            views = [v.to(device) for v in views]
            labels = labels.to(device).float()
            optimizer.zero_grad()
            loss = criterion(model(views).view(-1), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # 검증
        model.eval()
        val_probs, val_labels = [], []
        with torch.no_grad():
            for views, labels in val_loader:
                views = [v.to(device) for v in views]
                val_probs.extend(torch.sigmoid(model(views).view(-1)).cpu().numpy())
                val_labels.extend(labels.numpy())
        
        val_probs = np.array(val_probs)
        eps = 1e-15
        p = np.clip(val_probs, eps, 1-eps)
        logloss = -np.mean(np.array(val_labels) * np.log(p) + (1-np.array(val_labels)) * np.log(1 - p))
        
        print(f"Epoch {epoch} | Val LogLoss: {logloss:.4f}")
        if logloss < best_score:
            best_score = logloss
            torch.save(model.state_dict(), './models/best_model_v4.pth')
            print(f"  >>> Best Model Saved! Score: {best_score:.4f}")
        scheduler.step()

    # --- 테스트 및 결과 출력 ---
    print("\n[Start Inference with TTA]")
    model.load_state_dict(torch.load('./models/best_model_v4.pth'))
    model.eval()
    
    final_probs = []
    with torch.no_grad():
        for views in tqdm(test_loader, desc="Testing"):
            views = [v.to(device) for v in views]
            # TTA: 원본 + 좌우 반전 평균
            p1 = torch.sigmoid(model(views).view(-1))
            p2 = torch.sigmoid(model([torch.flip(v, [3]) for v in views]).view(-1))
            final_probs.extend(((p1 + p2) / 2).cpu().numpy())

    submission = pd.DataFrame({
        'id': test_df['id'],
        'unstable_prob': final_probs,
        'stable_prob': 1 - np.array(final_probs)
    })
    submission.to_csv('submission_v4.csv', index=False)
    print(f"\n✅ 최종 제출 파일 저장 완료: submission_v4.csv")
    print(f"🏆 최저 검증 손실(LogLoss): {best_score:.4f}")