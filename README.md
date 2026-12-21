# 꿀벌 질병 분류기 (beeDisease)

벌·유충 한 마리를 잘라낸 사진을 보고 7개 클래스 중 하나로 분류합니다. 목표는 **병든 개체를 놓치지 않는 것**입니다.

- 1순위 지표: **질병 재현율 평균**. 질병 5개 클래스(유충_응애, 유충_석고병, 유충_부저병, 성충_응애, 성충_날개불구바이러스감염증)의 재현율 평균입니다.
- 모델: ImageNet 사전학습 MobileNetV3-Small. GPU 없이 노트북 CPU로 학습합니다.
- 프로젝트 규칙은 [CLAUDE.md](CLAUDE.md), 설계는 [docs/superpowers/specs/](docs/superpowers/specs/)에 있습니다.

| id | 클래스 | 질병? |
|---|---|---|
| 0 | 유충_정상 | |
| 1 | 유충_응애 | ✔ |
| 2 | 유충_석고병 | ✔ |
| 3 | 유충_부저병 | ✔ |
| 4 | 성충_정상 | |
| 5 | 성충_응애 | ✔ |
| 6 | 성충_날개불구바이러스감염증 | ✔ |

## 1. 준비물

- Windows 10/11, Python **3.11**
- 디스크 여유 공간: **약 35GB**
  - zip 두 개 28GB
  - 잘라낸 사진 128px·224px 합계 약 3GB
- AI Hub 계정, 그리고 「꿀벌 질병 진단 이미지 데이터」(데이터셋 71667) 이용 승인

## 2. 설치

저장소 폴더(`beeDisease`)에서 PowerShell을 열고 차례로 실행합니다.

```powershell
py -3.11 -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

설치가 잘 됐는지 테스트로 확인합니다. 81개가 모두 통과하면 정상입니다.

```powershell
.venv\Scripts\python -m pytest -q
```

> **주의:** 모든 명령은 저장소 폴더에서 `.venv\Scripts\python -m src.<모듈>` 형태로 실행합니다.
> `python src\crop.py`처럼 파일을 직접 실행하거나 다른 Python을 쓰면 "src 모듈이 없다"는 오류가 납니다.

## 3. 데이터 받기

AI Hub 데이터셋 71667에서 **Validation 묶음 두 파일만** 받습니다.

| 파일 | 내용 | 용량 |
|---|---|---|
| VL.zip | 라벨(JSON) 31,095개 | 1.89GB |
| VS.zip | 사진(jpg) 31,095장 | 25.74GB |

두 파일을 `data\raw\`에 **이동**합니다. 복사하면 디스크가 모자랄 수 있습니다. 압축은 **풀지 않습니다**. 코드가 zip 안의 사진을 바로 읽습니다.

### 받는 방법

**방법 1: 웹사이트에서 직접 받기**

- 받는 동안 PC가 절전 모드에 들어가지 않게 합니다.
- 프로젝트가 OneDrive 안에 있다면 OneDrive 동기화를 일시 중지합니다.

**방법 2: API로 받기**

1. API 키를 환경 변수로 설정합니다. 키는 코드나 채팅에 붙여 넣지 않습니다.
2. 새 PowerShell 창을 열고 다운로드를 실행합니다.

```powershell
[Environment]::SetEnvironmentVariable("AIHUB_API_KEY", "<내 API 키>", "User")
```

```powershell
.venv\Scripts\python -m src.download
```

### 받은 뒤 꼭 확인할 것

처음 직접 받은 VS.zip은 가운데 약 10GB가 0으로 비어 있었습니다. 그런데도 크기가 맞고 탐색기에서도 정상처럼 보였습니다. 잘라내기 결과에서 `건너뜀` 수가 수십 건 이상이면 `data\reports\crop_skipped.csv`를 열어 봅니다. `bad_image`가 많으면 VS.zip을 다시 받습니다.

## 4. 실행 순서

### ① 잘라내기: 라벨 bbox대로 벌·유충을 잘라 저장

```powershell
.venv\Scripts\python -m src.crop
```

- 결과는 `data\crops\<클래스명>\*.jpg`(128×128)와 `data\splits\crop_records.csv`에 저장됩니다.
- 사진 31,095장에서 crop **117,201개**가 나와야 합니다. 20px 미만 박스 17개는 건너뜁니다.
- 시간이 오래 걸립니다. 중간에 멈춰도 다시 실행하면 이어서 합니다.

### ② 분할: train 6 : val 2 : test 2

```powershell
.venv\Scripts\python -m src.split
```

- 같은 사진에서 나온 crop은 같은 세트에 들어갑니다.
- 벌통 단위로 먼저 나눠 보고, 클래스 비율이 맞지 않으면 사진 단위 층화 분할로 바꿉니다. 이 데이터는 벌통이 30개뿐이라 **사진 단위**로 나뉩니다.
- train만 클래스당 최대 8,000개로 줄이고, 넘친 crop은 `unused.csv`에 넣습니다.
- 결과는 `data\splits\train.csv`, `val.csv`, `test.csv`, `unused.csv`와 `data\reports\split_summary.txt`입니다.
- 시드가 42로 고정되어 있어 누가 돌려도 같은 분할이 나옵니다.

### ③ 학습

```powershell
.venv\Scripts\python -u -m src.train
```

- 마지막 층만 3 epoch 학습한 뒤, 전체를 최대 10 epoch 미세조정합니다.
- val 질병 재현율 평균이 3 epoch 연속 오르지 않으면 멈춥니다.
- 결과는 `data\models\best.pt`(최고 점수 모델), `data\models\last.pt`(이어하기용), `data\reports\train_log.csv`입니다.
- 끝나면 `data\scoreboard.csv`에 val 결과가 한 줄 추가됩니다.
- 끊겼으면 `--resume`을 붙여 이어서 학습합니다.

### ④ 평가: test 세트, **딱 한 번만**

```powershell
.venv\Scripts\python -m src.evaluate
```

- test 세트는 최종 판정 때 한 번만 씁니다. 한 번 실행하면 `data\reports\test_metrics.json`이 생기고, 다시 실행하려면 `--force`가 필요합니다.
- 출력은 질병 재현율 평균, 정확도, macro F1, 클래스별 정밀도·재현율, 혼동 행렬(CSV·PNG)입니다. `scoreboard.csv`에 test 결과가 한 줄 추가됩니다.
- 224px 모델은 `$env:BEE_DATA_DIR = "$PWD\data\size224"`를 먼저 설정하고 실행합니다.
- 평가 뒤 숫자 3개(test 개수, 정확도, 질병 재현율 평균)를 혼동 행렬 손셈으로 다시 계산하고, test 혼동 행렬 그림(`figures\fig5_confusion_test.png`)을 만듭니다. 모델을 다시 돌리지 않습니다.

```powershell
.venv\Scripts\python -m src.final_check
```

### ⑤ 새 사진 예측

잘라낸 벌 사진 파일이나 폴더를 넣으면 됩니다.

```powershell
.venv\Scripts\python -m src.predict <사진 또는 폴더> --sort 분류결과
```

- 예측 결과는 `data\reports\predictions.csv`에 파일마다 예측 클래스와 7개 클래스 확률이 저장됩니다.
- `--sort`를 주면 예측 클래스별 폴더로 사진을 복사합니다.

## 5. 224px로 다시 해 보기

응애처럼 작은 증상을 잘 보려면 더 크게 잘라 학습합니다. 결과가 128px 결과와 섞이지 않도록 `BEE_DATA_DIR`로 폴더를 나눕니다. 같은 PowerShell 창에서 차례로 실행합니다.

```powershell
$env:BEE_DATA_DIR = "$PWD\data\size224"
```

```powershell
.venv\Scripts\python -m src.crop --label-zip data\raw\VL.zip --image-zip data\raw\VS.zip --crop-size 224
```

```powershell
.venv\Scripts\python -m src.split
```

```powershell
.venv\Scripts\python -u -m src.train --input-size 224
```

- 결과는 `data\size224\` 아래에 따로 쌓입니다.
- 224px 학습은 epoch당 약 30분 걸립니다(112px의 약 4배). 노트북은 충전기에 꽂아 둡니다.
- 224px 결과는 `data\size224\scoreboard.csv`에 따로 기록됩니다. 한 순위표에서 비교하려면 그 줄을 `data\scoreboard.csv`에 붙입니다. 제목 줄은 빼고 붙입니다.

```powershell
Get-Content data\size224\scoreboard.csv -Encoding utf8 | Select-Object -Skip 1 | Add-Content data\scoreboard.csv -Encoding utf8
```

## 6. 기준선·다른 모델과 비교

CNN과 비교할 기준선 2개와 고전 모델 2개를 학습합니다. 128px crop의 train·val만 쓰고, 결과는 `data\scoreboard.csv`에 한 줄씩 추가됩니다.

> 5단계에서 `BEE_DATA_DIR`를 바꿨다면, 같은 창에서 먼저 아래 명령으로 지웁니다. 그래야 `data\` 폴더를 씁니다.

```powershell
Remove-Item Env:BEE_DATA_DIR -ErrorAction SilentlyContinue
```

```powershell
.venv\Scripts\python -m src.classic
```

```powershell
.venv\Scripts\python -m src.human_rule
```

**`src.classic`이 만드는 모델 3개**

사진을 색 히스토그램 96개로 바꿔 씁니다. R·G·B·색상·채도·밝기 6가지 기준을 각각 16칸으로 나눈 비율입니다.
- `baseline_most_frequent`: 기준선. train에서 가장 많은 클래스만 계속 찍습니다.
- `hist_logreg`: 로지스틱 회귀
- `hist_random_forest`: 랜덤 포레스트, 나무 200그루

**`src.human_rule`이 만드는 사람 규칙 기준선**
- 길쭉함으로 성충과 유충을 나누고, 붉은 갈색·갈색·어두운 픽셀 비율로 질병을 고릅니다.
- 기준값은 train에서 "그 클래스 평균"과 "나머지 평균"의 중간값입니다.
- 기준값만 먼저 보려면 `--thresholds-only`를 붙입니다.

처음 실행할 때 사진 6만 2천 장의 특징을 재느라 몇 분 걸립니다. 결과는 `data\features\`에 저장되어, 다음부터는 빠릅니다. 클래스별 결과는 `data\reports\classic_val_report.txt`와 `human_rule_val_report.txt`에 저장됩니다.

## 7. 보고서 그림 만들기

필수 그림 5개를 `figures\`에 만듭니다. 6단계와 224px 학습(5단계)이 끝나 있어야 합니다.

```powershell
.venv\Scripts\python -m src.figures
```

| 파일 | 그림 |
|---|---|
| `fig1_class_counts.png` | 탐색 그래프 ①: 클래스별 crop 개수 |
| `fig2_rule_features.png` | 탐색 그래프 ②: 클래스별 길쭉함·색 비율 분포 (train) |
| `fig3_scoreboard.png` | 순위표 막대그래프 (val) |
| `fig4_overfitting.png` | 과적합 그래프: 랜덤 포레스트 나무 깊이만 바꿈 |
| `fig5_confusion_val.png` | 혼동 행렬: CNN 224px (val) |

- 숫자는 `figures\scoreboard_val.csv`, `figures\overfitting_rf_depth.csv`에도 저장됩니다.
- 이 명령은 test.csv를 열지 않습니다. 그래서 `fig5_confusion_val.png`는 val 결과입니다. 최종 보고서에는 `src.final_check`가 만드는 `fig5_confusion_test.png`를 씁니다.

**4차시 해석 그림** (임계값, 모델이 본 곳, 특성 중요도)

```powershell
.venv\Scripts\python -m src.interpret
```

| 파일 | 그림 |
|---|---|
| `fig6_threshold.png` | 임계값을 옮길 때 정밀도·재현율: (가) 질병인가? (나) 성충_응애인가? |
| `fig7_gradcam.png` | Grad-CAM: CNN 224px가 사진의 어디를 보고 판단했나 |
| `fig8_rf_importance.png` | 랜덤 포레스트 특성 중요도 상위 15칸 |

- 숫자는 `figures\threshold_disease.csv`, `threshold_adult_mite.csv`, `rf_importance.csv`에 저장됩니다.
- Grad-CAM은 새 라이브러리 없이 PyTorch로 직접 구현했습니다.

## 8. 결과

**최종 판정 (test 세트 23,073개, 한 번만 평가)**: CNN 224px — 질병 재현율 평균 **0.913**, 정확도 0.913, macro F1 0.819. val(0.918 / 0.921 / 0.822)과 거의 같습니다.

| 클래스 | test 재현율 | test 정밀도 |
|---|---|---|
| 유충_정상 | 0.987 | 0.992 |
| 유충_응애 | 0.995 | 0.991 |
| 유충_석고병 | 0.916 | 0.751 |
| 유충_부저병 | 0.867 | 0.944 |
| 성충_정상 | 0.817 | 0.991 |
| 성충_응애 | 0.807 | 0.077 |
| 성충_날개불구바이러스감염증 | 0.979 | 0.989 |

**모델 비교 (val 세트)**: 같은 train/val 사진으로 비교했습니다.

| 순위 | 모델 | 입력 | 질병 재현율 평균 | 정확도 | macro F1 |
|---|---|---|---|---|---|
| 1 | CNN (MobileNetV3-Small) | 224px 사진 | **0.918** | 0.921 | **0.822** |
| 2 | CNN (MobileNetV3-Small) | 112px 사진 | 0.887 | 0.894 | 0.798 |
| 3 | 로지스틱 회귀 | 색 히스토그램 | 0.764 | 0.772 | 0.676 |
| 4 | 랜덤 포레스트 | 색 히스토그램 | 0.727 | **0.927** | 0.800 |
| 5 | 기준선: 사람 규칙 | 길쭉함·색 비율 | 0.206 | 0.234 | 0.162 |
| 6 | 기준선: 가장 많은 클래스만 | 없음 | 0.000 | 0.367 | 0.077 |

- 정확도만 보면 랜덤 포레스트가 1등입니다. 하지만 성충_응애를 9%밖에 찾지 못해서, 1순위 지표로는 4등입니다.
- 랜덤 포레스트는 나무 깊이를 10으로 제한하면 val 질병 재현율이 0.792까지 오릅니다. 깊이 제한이 없으면 train 0.999, val 0.724로 과적합입니다(그림 4).
- **가장 큰 약점은 성충_응애 오경보입니다.** 224px 모델은 진짜 응애의 83%를 찾지만, 정상 성충 1,070마리도 응애로 판정합니다(정밀도 0.083). train에 성충_응애가 345개뿐인 것도 원인입니다.
- 유충_부저병을 유충_석고병으로 헷갈리는 경우도 있습니다(val에서 500개).
- 한계: 벌통 단위로 나누지 못했기 때문에, 같은 벌통에서 연속으로 찍은 사진이 train과 val/test에 함께 들어갈 수 있습니다. 그래서 점수가 실제보다 좋게 나올 수 있습니다.

## 9. 폴더 구조

```
beeDisease/
  CLAUDE.md          프로젝트 규칙
  README.md          이 문서
  ai_log.md          AI 사용 기록 (보고서 부록)
  requirements.txt
  src/
    config.py        클래스 목록, 데이터 폴더 경로
    download.py      AI Hub API 다운로드
    crop.py          zip에서 bbox대로 잘라내기
    split.py         train/val/test 분할
    dataset.py       사진 불러오기·증강
    train.py         학습
    evaluate.py      test 평가 (최종 판정 때 한 번)
    final_check.py   test 숫자 3개 검산·test 혼동 행렬 그림 (5차시)
    predict.py       새 사진 예측
    classic.py       기준선 + 색 히스토그램 모델 (로지스틱 회귀, 랜덤 포레스트)
    human_rule.py    사람 규칙 기준선
    figures.py       보고서 필수 그림 5개
    interpret.py     임계값·Grad-CAM·특성 중요도 그림 (4차시)
  tests/             pytest 단위 테스트
  figures/           보고서 그림 (PNG)과 그 숫자 (CSV)
  data/              ← git에 올라가지 않음 (용량이 큼)
    raw/             VL.zip, VS.zip
    crops/           잘라낸 128px 사진
    splits/          train/val/test/unused.csv
    models/          best.pt, last.pt
    features/        색 히스토그램·규칙 특징 저장본
    reports/         학습 로그, 분할 요약, 평가 결과
    scoreboard.csv   모델 결과 순위표
    size224/         224px로 다시 한 결과 (같은 구조)
```

`data\`는 `.gitignore`에 있어서 저장소에 없습니다. 위 3~7단계를 따라 하면 직접 만들 수 있습니다. 시드가 42로 고정되어 있어서 분할은 똑같이 나옵니다. 학습 점수는 CPU 연산 순서 차이 때문에 소수 둘째 자리 정도까지 조금 다를 수 있습니다.
