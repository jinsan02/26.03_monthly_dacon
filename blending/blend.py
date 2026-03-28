import pandas as pd
import numpy as np

# 1. 파일 로드
v10 = pd.read_csv('submission_v10.csv') # 기존 강자
v11 = pd.read_csv('submission_v11.csv') # 현재 최고 점수 (0.141)

# 2. 가중치 블렌딩 (v11이 더 우세하므로 높은 비중 부여)
# 비율은 0.7(v11) : 0.3(v10) 또는 0.8 : 0.2를 추천합니다.
blend_unstable = (v11['unstable_prob'] * 0.7) + (v10['unstable_prob'] * 0.3)

# 3. 결과 저장 (Clipping으로 LogLoss 리스크 방지)
submission = pd.DataFrame({
    'id': v11['id'],
    'unstable_prob': np.clip(blend_unstable, 0.005, 0.995),
    'stable_prob': 1 - np.clip(blend_unstable, 0.005, 0.995)
})

submission.to_csv('submission_v12_final_ensemble.csv', index=False)
print("🚀 최종 앙상블 완료! 0.13 미만 진입을 노려봅시다.")