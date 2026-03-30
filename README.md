# 구조물 안정성 물리 추론 AI (2026.03 Monthly Dacon)

2개 시점(Front, Top) 이미지를 함께 사용하는 멀티뷰 분류 파이프라인입니다. 
CNN과 Transformer의 하이브리드 구조를 활용하여 물리적 안정성을 추론합니다.

## 🏁 최종 대회 결과 (Final Results)

- **Best Model**: `v22 (Hybrid Ensemble)`
- **Public Score**: **0.01295** (13위 / 데이터 50% 기준)
- **Private Score**: **0.02982** (40위 / 데이터 100% 기준)
- **Status**: 대회 종료 (최종 40위 마무리)

---

## 🧪 실험 기록 및 히스토리 (Experiment History)

가장 기초적인 모델부터 최고점을 경신하기까지의 주요 단계별 기록입니다.

| 버전 | 주요 변경 사항 | Public Score | 비고 |
|:---:|:---|:---:|:---|
| **v17** | ConvNeXt-Small 단독, 224 Res, 0.001 Clipping | 0.0152 | 베이스라인 확립 |
| **v19** | 클리핑 완화 테스트 (0.003) | 0.0169 | 성능 하락 (클리핑 강화 필요성 확인) |
| **v20** | 클리핑 강화 (0.0005) | 0.0149 | **첫 0.014대 진입** |
| **v21** | Raw Sigmoid 수준 클리핑 (~0.0004) | 0.01492 | 클리핑 임계점 도달 |
| **v22** | **Hybrid 도입 (ConvNeXt-S + Swin-V2-S)** | **0.01295** | **최고 기록**, CNN-Transformer 결합 |
| **v24** | 384 High-Res + 8-TTA 도전 | - | 확신도 급락(Confidence Drop) 이슈 발생 |
| **v25** | **Balance Mode (288 Res + 4-TTA + AMP)** | - | 리팩토링 및 8GB VRAM 최적화 완료 |

---

## 🚀 핵심 기술 전략 (Key Strategies)

### 1. Hybrid Architecture (v22+)
- **ConvNeXt (CNN)**: 블록 사이의 미세한 유격 및 국소적 기하학 특징 포착에 특화
- **Swin Transformer V2**: 이미지 전체의 전역적 상관관계 및 구조적 안정성 분석에 특화
- **Feature Fusion**: 두 백본의 특징 벡터를 결합하여 분류기가 입체적으로 판단하도록 설계



### 2. 정밀 추론 전략 (TTA & Clipping)
- **4-TTA**: 원본, 좌우/상하 반전, 센터 크롭(Center Crop)을 통한 다각도 검증
- **Extreme Clipping (0.0001)**: 모델의 높은 정답률을 바탕으로 LogLoss 보너스를 극대화

---

## 🧠 대회 회고 및 Lessons Learned

### 1. 로그 손실(Log Loss)과 클리핑의 양날의 검
이번 대회 점수 경신의 핵심이었던 **0.0001 클리핑**은 Public 점수를 획기적으로 낮췄으나, Private에서는 독이 되었습니다.
- **교훈**: $0.9999$로 확신한 샘플이 단 하나라도 오답일 경우, 전체 평균 Loss가 수직 상승하는 리스크를 확인했습니다. 리더보드 점수에 과적합된 클리핑보다는 일반화 성능을 고려한 보수적인 접근의 중요성을 배웠습니다.

### 2. Public vs Private "Shake-up" 체감
Public 13위에서 Private 40위로 밀려난 과정을 통해 **'리더보드 쉐이크업'**을 직접 경험했습니다.
- **교훈**: 데이터의 50%만 평가하는 Public 점수는 모델의 전체 성능을 보장하지 않습니다. 리더보드 순위보다 **교차 검증(Cross-Validation)** 점수의 안정성을 더 신뢰해야 함을 깨달았습니다.

### 3. 하드웨어 제약 조건 극대화 (8GB VRAM)
RTX 5060 8GB 환경에서 고해상도 하이브리드 모델을 돌리기 위해 AMP(Mixed Precision)와 해상도/배치 사이즈의 최적 밸런스(288 Res / Batch 6)를 찾아내는 과정을 거쳤습니다.
- **성과**: 한정된 자원 안에서도 효율적인 리팩토링과 학습 파이프라인(SWA, 체크포인트 등) 구축을 통해 전문적인 딥러닝 운영 능력을 길렀습니다.

---

## 📂 디렉토리 구조

```text
26.03_monthly_dacon/
├── data/                  # Train/Dev/Test 원본 및 증강 데이터
├── models/                # 학습된 가중치 (.pth)
├── submission/            # 제출 파일 히스토리
├── train_scripts/         # 버전별 학습 스크립트 (v17 ~ v25)
├── README.md              # 프로젝트 리포트
└── requirements.txt       # 개발 환경 설정
