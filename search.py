import cv2
import os
import pandas as pd
import numpy as np
from tqdm.auto import tqdm

def analyze_collapse():
    df = pd.read_csv('./data/train.csv')
    unstable_df = df[df['label'] == 'unstable']
    collapse_times = []

    print("🔍 [Analysis] unstable 영상의 붕괴 시작 시점 분석 중...")
    
    for _, row in tqdm(unstable_df.iterrows(), total=len(unstable_df)):
        sid = str(row['id'])
        v_path = f"./data/train/{sid}/simulation.mp4"
        
        if not os.path.exists(v_path): continue
        
        cap = cv2.VideoCapture(v_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        ret, first_frame = cap.read()
        if not ret: continue
        
        # 첫 프레임을 기준으로 차이 계산 (그레이스케일 변환)
        prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
        
        frame_idx = 0
        collapse_detected = False
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame_idx += 1
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # 프레임 간 차이 계산
            diff = cv2.absdiff(prev_gray, gray)
            mean_diff = np.mean(diff)
            
            # 변화량이 임계값(2.0)을 넘으면 움직임이 시작된 것으로 판단
            if mean_diff > 2.0:
                collapse_time = frame_idx / fps
                collapse_times.append(collapse_time)
                collapse_detected = True
                break
        
        cap.release()

    if collapse_times:
        print("\n📊 [붕괴 시점 통계 결과]")
        print(f"  - 평균 붕괴 시작: {np.mean(collapse_times):.4f}초")
        print(f"  - 최소 붕괴 시작: {np.min(collapse_times):.4f}초")
        print(f"  - 최대 붕괴 시작: {np.max(collapse_times):.4f}초")
        return np.min(collapse_times)
    else:
        print("❌ 분석할 수 있는 영상이 없습니다.")
        return None

if __name__ == '__main__':
    min_time = analyze_collapse()