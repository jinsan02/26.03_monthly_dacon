# 구조물 안정성 물리 추론

구조물을 앞과 위에서 촬영한 이미지로 안정성을 예측했습니다.

## 1. 팀 소개

DACON 3월 대회

| [노진산](https://github.com/jinsan02) |
|---|
| 멀티뷰 분류 실험 기록 |

## 2. 프로젝트 개요

한 시점에서는 블록 사이 간격이나 겹침을 놓칠 수 있습니다.  
국소 특징과 구조물 전체 배치를 함께 읽는 모델을 비교했습니다.  
공개·최종 평가에 사용된 데이터 비율도 달랐습니다.

**목표** 두 시점과 두 백본을 결합한 예측을 최종 평가에서 확인합니다.

## 3. 기술 스택

![Python](https://img.shields.io/badge/Python-34465A?style=flat-square) ![ConvNeXt](https://img.shields.io/badge/ConvNeXt-34465A?style=flat-square) ![Swin](https://img.shields.io/badge/Swin-34465A?style=flat-square)

## 4. WBS

| 작업 | 산출물 |
|---|---|
| 단일 백본 | [train_scripts/train_v17_0_151.py](https://github.com/jinsan02/26.03_monthly_dacon/blob/fe6a94b0755cad5e5573ec15f9a363f175415aca/train_scripts/train_v17_0_151.py) |
| 하이브리드 | [train_scripts/train_v22_0_129.py](https://github.com/jinsan02/26.03_monthly_dacon/blob/fe6a94b0755cad5e5573ec15f9a363f175415aca/train_scripts/train_v22_0_129.py) |
| 고해상도 비교 | [train_scripts/train_v24.py](https://github.com/jinsan02/26.03_monthly_dacon/blob/fe6a94b0755cad5e5573ec15f9a363f175415aca/train_scripts/train_v24.py) |

## 5. 요구사항 명세

공개 평가와 최종 평가의 점수·순위를 분리합니다.

[저장소 이슈 목록](https://github.com/jinsan02/26.03_monthly_dacon/issues) · [구현 근거](https://github.com/jinsan02/26.03_monthly_dacon/blob/fe6a94b0755cad5e5573ec15f9a363f175415aca/train_scripts/train_v24.py)

## 6. 데이터 구조

```mermaid
flowchart LR
    N0["구조물별 Front와 Top"] --> N1["모델 버전"] --> N2["예측"] --> N3["평가 분할별 점수"]
```

[Wiki · 데이터 구조](https://github.com/jinsan02/26.03_monthly_dacon/wiki/Portfolio-Guide#데이터-구조)

## 7. 주요 프로시저

```mermaid
flowchart LR
    N0["두 시점 이미지"] --> N1["백본별 특징"] --> N2["예측 결합"] --> N3["제출 결과"]
```

[Wiki · 기능 하나의 데이터 흐름](https://github.com/jinsan02/26.03_monthly_dacon/wiki/Portfolio-Guide#데이터-흐름)

## 8. 수행 결과

v22는 데이터 50% 공개 평가에서 0.01295·13위, 전체 비공개 평가에서 0.02982·최종 40위였습니다.

[기존 상세 문서](https://github.com/jinsan02/26.03_monthly_dacon/blob/fe6a94b0755cad5e5573ec15f9a363f175415aca/README.md)

## 9. 회고

정면과 위에서 본 이미지를 결합한 모델은 공개 평가에서 13위였지만, 전체 데이터를 쓴 최종 평가에서는 40위였습니다.  
공개 순위만 봤다면 모델 조합의 효과를 과대평가했을 겁니다.  
두 결과에 평가 데이터 비율을 함께 남긴 이유입니다.
