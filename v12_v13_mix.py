import pandas as pd
import numpy as np
import os

# 1. 파일 경로 설정 (알려주신 submission/ 폴더 반영)
path = './submission/'
v12_file = os.path.join(path, '0_035.csv')           # Public 최고점 (ConvNeXt)
v13_file = os.path.join(path, '0_036.csv') # 일반화 모델 (SWA)

# 2. 데이터 로드
v12 = pd.read_csv(v12_file)
v13 = pd.read_csv(v13_file)

print(f"✅ 파일 로드 완료: {v12_file}, {v13_file}")

# 3. 가중치 앙상블 (Soft Voting)
# v12의 예리함과 v13의 안정성을 5:5로 섞어 밸런스를 잡습니다.
# 만약 v12에 더 확신이 있다면 0.6:0.4 비율도 좋습니다.
w12, w13 = 0.5, 0.5
blend_unstable = (v12['unstable_prob'] * w12) + (v13['unstable_prob'] * w13)

# 4. 결과 저장 및 클리핑
# LogLoss 벌점을 방어하기 위해 극단적인 확률값(0 또는 1)을 미세하게 조정합니다.
submission = pd.DataFrame({
    'id': v12['id'],
    'unstable_prob': np.clip(blend_unstable, 0.0025, 0.9975),
    'stable_prob': 1 - np.clip(blend_unstable, 0.0025, 0.9975)
})

output_name = 'submission_v14_final_ensemble.csv'
submission.to_csv(os.path.join(path, output_name), index=False)

print(f"🚀 최종 앙상블 파일 생성 완료: {os.path.join(path, output_name)}")