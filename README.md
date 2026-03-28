```markdown
# 구조물 안정성 물리 추론 AI (2026.03 Monthly Dacon)

2개 시점(Front, Top) 이미지를 함께 사용하는 멀티뷰 분류 파이프라인입니다. 실험용 학습 스크립트(train 버전별), 블렌딩 스크립트, 유틸 스크립트를 분리해 운영합니다.

## 최고 성능

- Best Version: `v22`
- Best Score: `0.0129518211`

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
