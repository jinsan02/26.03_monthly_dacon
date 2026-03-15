import pandas as pd
import numpy as np

# 현재 0.0129 점수의 v22 결과 로드
v22 = pd.read_csv('submission_v22_hybrid_ensemble.csv')

# 클리핑을 0.00001로 극한까지 해제
submission = pd.DataFrame({
    'id': v22['id'],
    'unstable_prob': np.clip(v22['unstable_prob'], 0.00001, 0.99999),
    'stable_prob': 1 - np.clip(v22['unstable_prob'], 0.00001, 0.99999)
})

submission.to_csv('submission_v23_extreme_clipping.csv', index=False)