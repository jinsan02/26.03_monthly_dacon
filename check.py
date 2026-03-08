import cv2
import os
import pandas as pd
from tqdm import tqdm

def extract_last_frame(data_dir='./data/train'):
    train_df = pd.read_csv('./data/train.csv')
    new_rows = []
    
    for idx, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Extracting Frames"):
        sample_id = row['id']
        video_path = os.path.join(data_dir, sample_id, 'simulation.mp4')
        
        if not os.path.exists(video_path):
            continue
            
        cap = cv2.VideoCapture(video_path)
        # 영상의 마지막 프레임으로 이동
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
        
        ret, frame = cap.read()
        if ret:
            # 추출된 프레임을 'front_aug.png'로 저장
            save_path = os.path.join(data_dir, sample_id, 'front_aug.png')
            cv2.imwrite(save_path, frame)
            
            # 새로운 데이터 정보를 리스트에 추가 (id_aug 형태로 구분)
            new_rows.append({
                'id': f"{sample_id}_aug",
                'label': row['label'],
                'original_id': sample_id # 원본 참조용
            })
        cap.release()
        
    # 새로운 데이터프레임 생성 및 저장
    aug_df = pd.DataFrame(new_rows)
    aug_df.to_csv('./data/train_augmented.csv', index=False)
    print(f"✅ 증강 데이터 생성 완료: {len(aug_df)}개 샘플 추가")

# 실행
extract_last_frame()