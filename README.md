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
