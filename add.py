import cv2
import os
import pandas as pd
from tqdm.auto import tqdm

def extract_balanced_frames(target_times=[0.2, 0.4]):
    df = pd.read_csv('./data/train.csv')
    augmented_rows = []

    print(f"📸 [Augmentation] {target_times}초 지점 프레임 추출 시작...")
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        sid = str(row['id'])
        v_path = f"./data/train/{sid}/simulation.mp4"
        
        # 기본 0초 이미지는 항상 포함 (기존 front.png)
        row_0s = row.copy()
        row_0s['img_path'] = "front.png"
        augmented_rows.append(row_0s)

        if os.path.exists(v_path):
            cap = cv2.VideoCapture(v_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            for sec in target_times:
                frame_idx = int(sec * fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if ret:
                    # 파일명: front_0.2s.png 형태로 저장
                    save_name = f"front_{sec}s.png"
                    cv2.imwrite(os.path.join(f"./data/train/{sid}", save_name), frame)
                    
                    new_row = row.copy()
                    new_row['img_path'] = save_name
                    augmented_rows.append(new_row)
            cap.release()
            
    # 새 데이터프레임 저장 (학습 코드에서 이 CSV를 읽어서 사용)
    new_df = pd.DataFrame(augmented_rows)
    new_df.to_csv('./data/train_v10_augmented.csv', index=False)
    print(f"✅ 완료! 총 데이터 수: {len(new_df)}개 (기본 대비 {len(target_times)+1}배 증강)")

if __name__ == '__main__':
    # 평균 0.3s, 최소 0.06s임을 고려하여 0.1s와 0.2s만 추출합니다.
    # 0.4s 이상은 이미 무너진 경우가 많아 제외하는 것이 안전합니다.
    extract_balanced_frames(target_times=[0.1, 0.2])