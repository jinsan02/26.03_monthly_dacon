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
# 1. 설정 (ViT는 하이퍼파라미터에 민감합니다)
# ==========================================
CFG = {
    'IMG_SIZE': 224,
    'EPOCHS': 30,           # ViT는 CNN보다 천천히 배웁니다.
    'LEARNING_RATE': 5e-5,  # [핵심] ViT는 매우 작은 LR이 필요합니다.
    'BATCH_SIZE': 16,
    'SEED': 42,
    'MODEL_NAME': 'vit_tiny_patch16_224' # 데이터가 적으므로 Tiny 모델 권장
}

def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

seed_everything(CFG['SEED'])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. 데이터셋 및 증강 (v3와 동일하게 강력한 증강 유지)
# ==========================================
train_transform = transforms.Compose([
    transforms.Resize((CFG['IMG_SIZE'], CFG['IMG_SIZE'])),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3), # 조명 변화에 더 강하게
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

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        sample_id = str(self.df.iloc[idx]['id'])
        folder_path = os.path.join(self.root_dir, sample_id)
        views = []
        for name in ["front", "top"]:
            img_path = os.path.join(folder_path, f"{name}.png")
            image = Image.open(img_path).convert("RGB")
            if self.transform: image = self.transform(image)
            views.append(image)
        if self.is_test: return views
        label = self.label_map[self.df.iloc[idx]['label']]
        return views, label

# ==========================================
# 3. 모델 정의 (Cross-View Attention ViT)
# ==========================================


class MultiViewViT(nn.Module):
    def __init__(self, model_name=CFG['MODEL_NAME'], num_classes=1):
        super(MultiViewViT, self).__init__()
        # timm을 통해 사전학습된 ViT 로드
        self.backbone = timm.create_model(model_name, pretrained=True)
        
        # ViT의 내부 컴포넌트 추출
        self.patch_embed = self.backbone.patch_embed
        self.cls_token = self.backbone.cls_token
        self.pos_embed = self.backbone.pos_embed
        self.pos_drop = self.backbone.pos_drop
        self.blocks = self.backbone.blocks
        self.norm = self.backbone.norm
        
        # Classifier: ViT Tiny의 dimension은 192입니다.
        self.head = nn.Linear(self.backbone.num_features, num_classes)

    def forward(self, views):
        # 1. 패치 임베딩 (Front, Top 각각)
        x1 = self.patch_embed(views[0]) # (B, 196, 192)
        x2 = self.patch_embed(views[1]) # (B, 196, 192)
        
        # 2. 두 뷰의 패치를 하나로 이어붙임 (Token Fusion)
        x = torch.cat((x1, x2), dim=1) # (B, 392, 192)
        
        # 3. CLS 토큰 추가
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1) # (B, 393, 192)
        
        # 4. Positional Embedding (단순화를 위해 앞부분만 사용하거나 보간)
        # 2뷰용 pos_embed를 새로 정의하는 것이 좋지만, 
        # 우선 기본 pos_embed를 두 번 반복해서 합치는 방식으로 처리
        pos_embed = torch.cat([self.pos_embed[:, :1, :], 
                               self.pos_embed[:, 1:, :], 
                               self.pos_embed[:, 1:, :]], dim=1)
        x = x + pos_embed
        x = self.pos_drop(x)
        
        # 5. Transformer Blocks 통과
        for block in self.blocks:
            x = block(x)
            
        x = self.norm(x)
        
        # 6. 최종 분류 (CLS 토큰 사용)
        return self.head(x[:, 0])

# ==========================================
# 4. 학습/검증 로직 (v3와 유사하되 Scheduler 조정)
# ==========================================
train_df = pd.read_csv('./data/train.csv')
val_df = pd.read_csv('./data/dev.csv')
test_df = pd.read_csv('./data/sample_submission.csv')

train_loader = DataLoader(MultiViewDataset(train_df, './data/train', train_transform), batch_size=CFG['BATCH_SIZE'], shuffle=True)
val_loader = DataLoader(MultiViewDataset(val_df, './data/dev', test_transform), batch_size=CFG['BATCH_SIZE'], shuffle=False)
test_loader = DataLoader(MultiViewDataset(test_df, './data/test', test_transform, is_test=True), batch_size=CFG['BATCH_SIZE'], shuffle=False)

model = MultiViewViT().to(device)
criterion = nn.BCEWithLogitsLoss()
# AdamW와 낮은 Learning Rate가 ViT의 핵심입니다.
optimizer = optim.AdamW(model.parameters(), lr=CFG['LEARNING_RATE'], weight_decay=0.05)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG['EPOCHS'])

best_score = float('inf')

print(f"\n[Start Training ViT - {CFG['MODEL_NAME']}]")
for epoch in range(1, CFG['EPOCHS'] + 1):
    model.train()
    train_loss = 0
    for views, labels in tqdm(train_loader, desc=f"Epoch {epoch}"):
        views = [v.to(device) for v in views]
        labels = labels.to(device).float()
        optimizer.zero_grad()
        outputs = model(views).view(-1)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    
    # Validation
    model.eval()
    val_probs, val_labels = [], []
    with torch.no_grad():
        for views, labels in val_loader:
            views = [v.to(device) for v in views]
            outputs = model(views).view(-1)
            val_probs.extend(torch.sigmoid(outputs).cpu().numpy())
            val_labels.extend(labels.numpy())
    
    val_probs = np.array(val_probs)
    eps = 1e-15
    p = np.clip(val_probs, eps, 1-eps)
    logloss = -np.mean(np.array(val_labels) * np.log(p) + (1-np.array(val_labels)) * np.log(1-p))
    
    print(f"Epoch {epoch} | Train Loss: {train_loss/len(train_loader):.4f} | Val LogLoss: {logloss:.4f}")
    
    if logloss < best_score:
        best_score = logloss
        torch.save(model.state_dict(), './models/best_model_vit.pth')
        print(f"  >>> New Best Model Saved!")
    
    scheduler.step()

# ==========================================
# 5. TTA 적용 추론
# ==========================================
print("\n[Inference with TTA]")
model.load_state_dict(torch.load('./models/best_model_vit.pth'))
model.eval()
final_probs = []
with torch.no_grad():
    for views in tqdm(test_loader):
        views = [v.to(device) for v in views]
        p_orig = torch.sigmoid(model(views).view(-1))
        # TTA: 좌우 반전
        views_flip = [torch.flip(v, [3]) for v in views]
        p_flip = torch.sigmoid(model(views_flip).view(-1))
        final_probs.extend(((p_orig + p_flip) / 2).cpu().numpy())

submission = pd.DataFrame({'id': test_df['id'], 'unstable_prob': final_probs, 'stable_prob': 1 - np.array(final_probs)})
submission.to_csv('submission_vit.csv', index=False)
print("Done!")