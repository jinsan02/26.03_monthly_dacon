```markdown
# 구조물 안정성 물리 추론 AI (2026.03 Monthly Dacon)

2개 시점(Front, Top) 이미지를 함께 사용하는 멀티뷰 분류 파이프라인입니다. 실험용 학습 스크립트(train 버전별), 블렌딩 스크립트, 유틸 스크립트를 분리해 운영합니다.

## 최고 성능

- Best Version: `v22`
- Best Score: `0.0129518211`
- **핵심 전략**: ConvNeXt-Small + Swin-V2-Small 하이브리드 아키텍처 & 0.0001 극공격형 클리핑

## 🧪 실험 기록 및 업데이트 히스토리 (Experiment History)

가장 기초적인 모델부터 최고점을 경신하기까지의 주요 마일스톤입니다.

| 버전 | 주요 변경 사항 | Public Score | 비고 |
|:---:|:---|:---:|:---|
| **v17** | ConvNeXt-Small 단독, 224 Res, 0.001 Clipping | 0.0152 | 베이스라인 확립 |
| **v19** | 클리핑 완화 테스트 (0.003) | 0.0169 | 성능 하락 (클리핑 강화 필요성 확인) |
| **v20** | 클리핑 강화 (0.0005) | 0.0149 | **첫 0.014대 진입**, 모델 확신도 보너스 획득 |
| **v21** | Raw Sigmoid 수준 클리핑 (~0.0004) | 0.01492 | 클리핑 조절의 한계 도달 (Plateau) |
| **v22** | **Hybrid 도입 (ConvNeXt-S + Swin-V2-S)** | **0.01295** | **최고 기록**, CNN과 Transformer의 특징 결합 |
| **v24** | 384 High-Res + 8-TTA 도전 | - | 확신도 급락(Confidence Drop) 이슈 발생 |
| **v25** | **Balance Mode (288 Res + 4-TTA + AMP)** | *진행 중* | 리팩토링 및 8GB VRAM 최적화 완료 |

## 🚀 주요 기술적 특징 (Key Features)

### 1. Hybrid Architecture (v22+)
- **CNN (ConvNeXt)**: 국소적인 기하학적 특징 및 블록 사이의 미세한 유격 포착
- **Transformer (Swin V2)**: 이미지 전체의 전역적 상관관계 및 구조적 안정성 분석
- 두 모델의 특징 벡터를 결합(Feature Fusion)하여 분류기(Classifier) 학습

### 2. Test Time Augmentation (v24, v25)
- **4-TTA 전략**: 원본, 좌우 반전, 상하 반전, 센터 크롭(Center Crop) 평균화
- **Center Crop TTA**: 이미지를 약간 크게 키운 뒤 중앙부만 크롭하여 블록 배치에 집중

### 3. Optimization (v25)
- **AMP (Mixed Precision)**: RTX 5060 8GB 환경에서 학습 속도 및 메모리 효율 극대화
- **0.0001 Extreme Clipping**: 모델의 높은 정답률을 바탕으로 LogLoss 보너스를 극대화하는 공격적 설정

## 현재 디렉토리 구조

```text
26.03_monthly_dacon/
├── data/
│   ├── train/
│   ├── dev/
│   ├── test/
│   ├── train.csv
│   ├── train_v10_augmented.csv
│   ├── dev.csv
│   └── sample_submission.csv
├── models/                # 학습된 가중치(.pth)
├── submission/            # 제출 파일 보관
├── checkpoints/           # 학습 재개용 체크포인트
├── train_scripts/         # train_v*.py 버전 스크립트
├── blending/              # 블렌딩/앙상블 스크립트
├── utils/                 # 보조 스크립트(add/check/search/test)
├── requirements.txt
└── README.md
```

## 환경 설정

```bash
conda create -n ai_structure_reasoning python=3.10 -y
conda activate ai_structure_reasoning
pip install -r requirements.txt
```

## 실행 예시

### 학습 + 추론 (v25)

```bash
python train_scripts/train_v25.py
```

### 블렌딩

```bash
python blending/blend.py
```

## v25 스크립트 운영 포인트

- 체크포인트 주기 저장(`CHECKPOINT_EVERY`)으로 중단/재개 지원
- Fold 완료 마커 기반 스킵 처리로 재실행 시 완료 Fold 재학습 방지
- `NUM_WORKERS`, `PIN_MEMORY`, `PERSISTENT_WORKERS` 설정으로 로딩 병목 완화
- 시작/폴드 경계 메모리 정리 루틴으로 GPU 메모리 관리 보조

## 트러블슈팅

### CUDA 커널 에러 (`no kernel image is available`)

- 원인: GPU 아키텍처와 설치된 PyTorch 빌드 미스매치
- 대응:
	- Linux/WSL2에서 호환되는 CUDA/PyTorch 빌드 재설치
	- 임시로 CPU 실행

### 재실행 시 Fold가 이상하게 반복되는 경우

- `checkpoints/`의 `v25_fold*_done.txt`와 `v25_fold*_latest.pth` 상태 확인
- 특정 Fold를 다시 학습하려면 해당 Fold의 done 파일과 latest 체크포인트를 함께 정리

## 비고

- 본 저장소는 데이콘 대회 데이터셋 기반 실험 코드입니다.

🏁 대회 최종 결과 (Final Results)
 * Public Score: 0.01295 (13위 / 상위 50% 데이터 기준)
 * Private Score: 0.02982 (40위 / 전체 100% 데이터 기준)
 * 최종 결과: Public 대비 Private 순위 하락 (Shake-up 발생)

🧠 회고 및 배운 점 (Retrospective & Lessons Learned)
이번 대회를 마무리하며 모델의 성능 향상만큼이나 중요했던 데이터 사이언스적 교훈을 정리합니다.

1. 로그 손실(Log Loss)과 극단적 클리핑의 양날의 검
이번 프로젝트에서 점수 경신의 일등 공신이었던 0.0001 클리핑(Extreme Clipping) 전략은 리더보드 점수를 높이는 데 강력한 도구였으나, 프라이빗 점수 하락의 주요 원인이 되기도 했습니다.
 * 보너스와 벌금: 0.9999로 확신한 샘플이 정답일 경우 매우 낮은 Loss를 얻지만, 단 하나의 샘플이라도 오답일 경우 약 9.21이라는 거대한 페널티(평균 Loss를 급격히 상승시킴)를 받게 됩니다.
 * 교훈: Public 리더보드에 과하게 최적화된(Overfitting) 클리핑 수치는 모델의 일반화 성능(Generalization)을 저해할 수 있음을 깨달았습니다.

2. Public LB 점수와 실제 성능의 괴리 (Shake-up)
평가 데이터의 50%만 사용하는 Public 점수는 모델의 전체 성능을 대변하지 못한다는 것을 확인했습니다.
 * 현상: Public 13위에서 Private 40위로 밀려난 것은, 모델이 특정 데이터 분포에 편향되어 있었거나 검증 세트(Validation Set)가 전체 데이터의 다양성을 충분히 반영하지 못했음을 의미합니다.
 * 교훈: 리더보드 점수에 일희일비하기보다, **교차 검증(Cross-Validation)**의 평균 점수와 편차를 더 신뢰해야 한다는 데이터 분석의 기본 원칙을 다시 한번 체감했습니다.

3. 하이브리드 아키텍처의 가능성과 한계
ConvNeXt(CNN)와 Swin-V2(Transformer)를 결합한 하이브리드 모델은 확실히 단일 모델보다 뛰어난 특징 추출 능력을 보여주었습니다.
 * 성과: 이종 모델의 특징 결합을 통해 0.012대라는 고득점 모델을 구축하는 데 성공했습니다.
 * 교훈: 모델의 복잡도가 높아질수록 과적합의 위험도 커지므로, Dropout이나 Weight Decay와 같은 규제(Regularization) 기법의 정교한 튜닝이 필수적임을 배웠습니다.

🔚 결론 (Conclusion)
비록 최종 순위는 아쉬움이 남지만, **'모델 아키텍처 설계 -> 하이퍼파라미터 튜닝 -> TTA를 통한 추론 강화 -> 리팩토링 및 환경 최적화'**로 이어지는 전체 딥러닝 파이프라인을 직접 설계하고 운영하며 공학적으로 크게 성장할 수 있었던 소중한 경험이었습니다. 이 기록들은 다음 프로젝트에서 더 견고하고 안정적인 모델을 만드는 밑거름이 될 것입니다.


