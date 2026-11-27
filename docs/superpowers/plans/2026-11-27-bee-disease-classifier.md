# 꿀벌 질병 분류기 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** AI Hub 꿀벌 질병 데이터(Validation 묶음)를 받아 벌·유충 한 마리씩 잘라내고, CPU에서 MobileNetV3-Small로 7개 클래스 분류기를 학습·평가·사용할 수 있게 한다.

**Architecture:** `src/` 패키지 안에 단계별 모듈(download → crop → split → dataset/train → evaluate → predict)을 두고, 각 모듈은 `python -m src.<모듈>`로 실행한다. 단계 사이의 연결은 `data/` 아래 파일(zip, crop 이미지, CSV, 체크포인트)로만 한다. 공통 설정(클래스 목록, 경로)은 `src/config.py` 한 곳에 둔다.

**Tech Stack:** Python 3.11, PyTorch + torchvision(CPU), Pillow, pandas, numpy, scikit-learn, matplotlib, requests, pytest

**Spec:** `docs/superpowers/specs/2026-11-27-bee-disease-classifier-design.md`

## Global Constraints

- Python 3.11 가상환경 `.venv`(이 PC의 기본 python은 3.14라서 `py -3.11`로 만든다).
- PyTorch는 CPU 빌드(`--index-url https://download.pytorch.org/whl/cpu`).
- 데이터 루트: 환경 변수 `BEE_DATA_DIR`, 기본값 `beeDisease/data`.
- AI Hub API 키: 환경 변수 `AIHUB_API_KEY`에서만 읽는다. 코드·로그·출력에 키를 남기지 않는다.
- 데이터셋 키 71667, 파일키 VL.zip=521780, VS.zip=521779.
- 클래스 7개(순서 = 데이터셋 category id): 유충_정상, 유충_응애, 유충_석고병, 유충_부저병, 성충_정상, 성충_응애, 성충_날개불구바이러스감염증.
- bbox 형식 `[x1, y1, x2, y2]`(예시 JSON의 area 58932 = (988.4−829.2)×(425.23−55.05)로 확인).
- crop 128×128(비율 유지, 검정 여백), 한 변 20px 미만 bbox는 버림.
- 분할 train 60 : val 20 : test 20. 같은 사진의 crop은 같은 세트. 벌통 단위 우선, 클래스별 비율이 ±5%p 넘게 벗어나거나 세트에 클래스가 빠지면 사진 단위 층화 분할.
- train에만 클래스당 최대 8,000개 제한. val/test는 실제 분포 유지.
- 모델 MobileNetV3-Small(ImageNet 사전학습), 입력 112px, 1단계 분류층만 3 epoch, 2단계 전체 미세조정 최대 10 epoch(patience 3).
- **1순위 지표: 질병 재현율 평균** = 질병 5개 클래스(이름이 `_정상`으로 끝나지 않는 클래스: 유충_응애, 유충_석고병, 유충_부저병, 성충_응애, 성충_날개불구바이러스감염증) 중 정답에 실제로 나온 클래스들의 재현율 평균. 최고 모델 선택과 조기 종료 기준은 val 질병 재현율 평균. 정확도와 macro F1도 함께 기록한다.
- 분할 결과는 세트별 파일 `splits/train.csv`, `splits/val.csv`, `splits/test.csv`, `splits/unused.csv`로 저장한다. 학습 코드(`train.py`)는 `test.csv`를 절대 열지 않는다.
- test 세트는 사용자가 "최종 판정"이라고 말한 뒤에만 평가한다. `evaluate.py`는 결과가 있으면 `--force` 없이 다시 돌지 않는다.
- 모든 랜덤 시드는 42(`random_state=42`, `seed=42`, `torch.manual_seed(42)`).
- 모델 결과는 데이터 루트의 `scoreboard.csv`에 한 줄씩 추가한다(학습 끝: stage=val, 최종 판정: stage=test). 열: `timestamp,stage,model,input_size,epochs_run,best_epoch,accuracy,macro_f1,disease_recall,note`.
- 주석과 출력 메시지는 한국어로, 고등학생이 이해할 수 있게 쓴다.
- 계획에 없는 모델이나 라이브러리를 추가하지 않는다.
- 원본 zip 삭제는 자동으로 하지 않는다. 사용자 확인 후에만 지운다.
- 이 폴더는 git 저장소가 아니므로 커밋 단계는 두지 않는다.
- 모든 명령은 프로젝트 루트(`beeDisease`)에서 PowerShell로 실행한다.

## 파일 구조

| 파일 | 역할 |
|---|---|
| `requirements.txt` | torch 외 의존성 |
| `pytest.ini` | pytest가 프로젝트 루트를 import 경로로 쓰게 함 |
| `src/__init__.py` | 패키지 표시(빈 파일) |
| `src/config.py` | 클래스 목록, 데이터 경로(`DataPaths`) |
| `src/download.py` | AI Hub API 호출, tar 스트리밍 해제, part 병합, 디스크·OneDrive 확인 |
| `src/crop.py` | 라벨 파싱, bbox 잘라내기, zip에서 직접 읽어 crop 저장(이어하기 지원) |
| `src/split.py` | 벌통/사진 단위 분할, 균형 검사, train 개수 제한, 요약 리포트 |
| `src/dataset.py` | PyTorch Dataset, 변환(증강), 클래스 가중치 |
| `src/train.py` | 모델 생성, 2단계 학습, 체크포인트·이어하기, 학습된 모델 로드 |
| `src/evaluate.py` | 지표 계산, test 1회 평가, 혼동 행렬 저장 |
| `src/predict.py` | 이미지/폴더 예측, CSV 출력, 클래스별 폴더 정리 |
| `tests/conftest.py` | 가짜 crop 데이터셋 fixture |
| `tests/test_*.py` | 모듈별 테스트 |

---

### Task 1: 프로젝트 환경과 공통 설정

**Files:**
- Create: `requirements.txt`, `pytest.ini`, `src/__init__.py`, `src/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `src.config.PROJECT_ROOT: Path`
  - `src.config.CLASSES: list[str]` (7개, 위 순서), `CLASS_TO_IDX: dict[str, int]`, `NUM_CLASSES: int`, `SPLITS = ("train", "val", "test")`
  - `src.config.DataPaths(root: Path)` — 속성 `raw`, `crops`, `splits`, `models`, `reports`(모두 `Path`), 메서드 `ensure() -> DataPaths`(폴더 생성)
  - `src.config.get_paths(root: str | Path | None = None) -> DataPaths`

- [ ] **Step 1: 가상환경 만들고 의존성 설치**

`requirements.txt`:

```text
# torch, torchvision은 CPU 빌드를 따로 설치한다(아래 명령 참고).
pillow>=10.0
requests>=2.31
pandas>=2.0
numpy>=1.26
scikit-learn>=1.3
matplotlib>=3.8
pytest>=8.0
```

`pytest.ini`:

```ini
[pytest]
pythonpath = .
testpaths = tests
```

`src/__init__.py`: 빈 파일.

Run:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

Expected: 버전 두 개와 `False`가 출력된다.

- [ ] **Step 2: 실패하는 테스트 작성**

`tests/test_config.py`:

```python
from pathlib import Path

from src.config import CLASS_TO_IDX, CLASSES, NUM_CLASSES, PROJECT_ROOT, SPLITS, get_paths


def test_classes_follow_dataset_category_ids():
    assert NUM_CLASSES == 7
    assert CLASSES[0] == "유충_정상"
    assert CLASSES[3] == "유충_부저병"
    assert CLASSES[6] == "성충_날개불구바이러스감염증"
    assert CLASS_TO_IDX["성충_응애"] == 5
    assert SPLITS == ("train", "val", "test")


def test_default_data_dir_is_inside_project(monkeypatch):
    monkeypatch.delenv("BEE_DATA_DIR", raising=False)
    assert get_paths().root == PROJECT_ROOT / "data"


def test_env_override_and_ensure(monkeypatch, tmp_path):
    monkeypatch.setenv("BEE_DATA_DIR", str(tmp_path))
    paths = get_paths().ensure()
    assert paths.root == Path(tmp_path)
    for d in (paths.raw, paths.crops, paths.splits, paths.models, paths.reports):
        assert d.is_dir()
    assert paths.crops == tmp_path / "crops"


def test_explicit_root_beats_env(monkeypatch, tmp_path):
    monkeypatch.setenv("BEE_DATA_DIR", str(tmp_path / "env"))
    assert get_paths(tmp_path / "explicit").root == tmp_path / "explicit"
```

- [ ] **Step 3: 테스트가 실패하는지 확인**

Run: `.venv\Scripts\python -m pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.config'`

- [ ] **Step 4: 구현**

`src/config.py`:

```python
"""프로젝트 공통 설정: 클래스 목록과 데이터 경로."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 순서 = AI Hub 데이터셋의 category id (0~6)
CLASSES: list[str] = [
    "유충_정상",
    "유충_응애",
    "유충_석고병",
    "유충_부저병",
    "성충_정상",
    "성충_응애",
    "성충_날개불구바이러스감염증",
]
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class DataPaths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def crops(self) -> Path:
        return self.root / "crops"

    @property
    def splits(self) -> Path:
        return self.root / "splits"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    def ensure(self) -> "DataPaths":
        for d in (self.raw, self.crops, self.splits, self.models, self.reports):
            d.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(root: str | Path | None = None) -> DataPaths:
    if root is None:
        root = os.environ.get("BEE_DATA_DIR") or (PROJECT_ROOT / "data")
    return DataPaths(Path(root))
```

- [ ] **Step 5: 테스트 통과 확인**

Run: `.venv\Scripts\python -m pytest tests/test_config.py -v`
Expected: 4 passed

---

### Task 2: AI Hub 다운로드

**Files:**
- Create: `src/download.py`
- Test: `tests/test_download.py`

**Interfaces:**
- Consumes: `src.config.get_paths`
- Produces:
  - `DATASET_KEY = 71667`, `FILES: dict[str, tuple[int, float]]` = `{"VL.zip": (521780, 1.89), "VS.zip": (521779, 25.74)}`
  - `class DownloadError(RuntimeError)`
  - `is_under_onedrive(path: Path) -> bool`
  - `check_free_space(path: Path, need_bytes: int) -> None` (부족하면 `DownloadError`)
  - `extract_tar_stream(fileobj: BinaryIO, dest: Path) -> list[Path]`
  - `merge_parts(directory: Path) -> list[Path]`
  - `download_file(name: str, filekey: int, dest: Path, api_key: str, session=None) -> Path`
  - `main(argv: list[str] | None = None) -> int`

배경: AI Hub API(`https://api.aihub.or.kr/down/0.6/71667.do?fileSn=<파일키>`, 헤더 `apikey: <키>`)는 파일을 tar로 감싸서 보낸다. 큰 파일은 tar 안에 `<이름>.part0`, `.part1`… 로 들어 있다(공식 `aihubshell` v0.6 스크립트 기준). tar를 디스크에 저장하면 두 배 공간이 들기 때문에 스트리밍으로 풀고, part가 순서대로 오면 최종 파일에 바로 이어 쓴다. 순서가 어긋난 part만 따로 저장했다가 나중에 병합한다.

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_download.py`:

```python
import io
import tarfile
import zipfile
from pathlib import Path

import pytest

from src import download
from src.download import (
    DownloadError,
    check_free_space,
    download_file,
    extract_tar_stream,
    is_under_onedrive,
    merge_parts,
)


def _zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(5):
            zf.writestr(f"폴더/file_{i}.txt", "꿀벌" * 1000 + str(i))
    return buf.getvalue()


def _tar_bytes(members: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _split3(data: bytes) -> list[bytes]:
    a, b = len(data) // 3, 2 * len(data) // 3
    return [data[:a], data[a:b], data[b:]]


PREFIX = "068.꿀벌 질병 진단 이미지 데이터/3.개방데이터/1.데이터/Validation/01.원천데이터/"


def test_parts_in_order_are_written_straight_into_final_file(tmp_path):
    data = _zip_bytes()
    chunks = _split3(data)
    tar = _tar_bytes([(f"{PREFIX}VS.zip.part{i}", c) for i, c in enumerate(chunks)])
    extract_tar_stream(io.BytesIO(tar), tmp_path)
    assert (tmp_path / "VS.zip").read_bytes() == data
    assert not list(tmp_path.glob("*.part*"))


def test_out_of_order_parts_are_merged_correctly(tmp_path):
    data = _zip_bytes()
    chunks = _split3(data)
    order = [2, 0, 1]
    tar = _tar_bytes([(f"{PREFIX}VS.zip.part{i}", chunks[i]) for i in order])
    extract_tar_stream(io.BytesIO(tar), tmp_path)
    merge_parts(tmp_path)
    assert (tmp_path / "VS.zip").read_bytes() == data
    assert not list(tmp_path.glob("*.part*"))


def test_part0_arriving_late_is_handled(tmp_path):
    data = _zip_bytes()
    chunks = _split3(data)
    order = [1, 2, 0]
    tar = _tar_bytes([(f"{PREFIX}VS.zip.part{i}", chunks[i]) for i in order])
    extract_tar_stream(io.BytesIO(tar), tmp_path)
    merge_parts(tmp_path)
    assert (tmp_path / "VS.zip").read_bytes() == data


def test_plain_file_and_path_traversal_names_stay_in_dest(tmp_path):
    tar = _tar_bytes([("../../evil/VL.zip", b"abc")])
    written = extract_tar_stream(io.BytesIO(tar), tmp_path / "out")
    assert written == [tmp_path / "out" / "VL.zip"]
    assert (tmp_path / "out" / "VL.zip").read_bytes() == b"abc"


def test_check_free_space_raises_when_too_small(tmp_path):
    with pytest.raises(DownloadError, match="디스크 공간 부족"):
        check_free_space(tmp_path, 10**18)
    check_free_space(tmp_path, 1)  # 충분하면 통과


def test_is_under_onedrive(monkeypatch, tmp_path):
    monkeypatch.setenv("OneDrive", str(tmp_path / "OneDrive"))
    assert is_under_onedrive(tmp_path / "OneDrive" / "Documents" / "x")
    monkeypatch.delenv("OneDrive")
    monkeypatch.delenv("OneDriveConsumer", raising=False)
    monkeypatch.delenv("OneDriveCommercial", raising=False)
    assert not is_under_onedrive(tmp_path / "plain")


class FakeRaw(io.BytesIO):
    decode_content = False


class FakeResponse:
    def __init__(self, status: int, body: bytes):
        self.status_code = status
        self.raw = FakeRaw(body)
        self.text = body.decode("utf-8", errors="replace")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeSession:
    def __init__(self, response: FakeResponse):
        self.response = response
        self.calls = []

    def get(self, url, params=None, headers=None, stream=False, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers})
        return self.response


def test_download_file_success(tmp_path):
    data = _zip_bytes()
    tar = _tar_bytes([(f"{PREFIX}VS.zip.part{i}", c) for i, c in enumerate(_split3(data))])
    session = FakeSession(FakeResponse(200, tar))
    out = download_file("VS.zip", 521779, tmp_path, "secret-key", session=session)
    assert out == tmp_path / "VS.zip"
    assert zipfile.is_zipfile(out)
    call = session.calls[0]
    assert call["url"] == "https://api.aihub.or.kr/down/0.6/71667.do"
    assert call["params"] == {"fileSn": 521779}
    assert call["headers"] == {"apikey": "secret-key"}


def test_download_file_http_error_does_not_leak_key(tmp_path):
    session = FakeSession(FakeResponse(401, "권한 없음".encode("utf-8")))
    with pytest.raises(DownloadError) as exc:
        download_file("VL.zip", 521780, tmp_path, "secret-key", session=session)
    assert "401" in str(exc.value)
    assert "secret-key" not in str(exc.value)


def test_download_file_rejects_non_zip(tmp_path):
    tar = _tar_bytes([(f"{PREFIX}VL.zip", b"not a zip")])
    with pytest.raises(DownloadError, match="올바른 zip"):
        download_file("VL.zip", 521780, tmp_path, "k", session=FakeSession(FakeResponse(200, tar)))


def test_main_without_api_key_returns_2(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("BEE_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("AIHUB_API_KEY", raising=False)
    assert download.main([]) == 2
    assert "AIHUB_API_KEY" in capsys.readouterr().err
```

- [ ] **Step 2: 테스트가 실패하는지 확인**

Run: `.venv\Scripts\python -m pytest tests/test_download.py -v`
Expected: FAIL — `ImportError: cannot import name ... from 'src.download'` (또는 모듈 없음)

- [ ] **Step 3: 구현**

`src/download.py`:

```python
"""AI Hub에서 꿀벌 질병 데이터(Validation)를 받는다.

AI Hub API는 요청한 파일을 tar로 감싸서 보내고, 큰 파일은 tar 안에서
<이름>.part0, .part1 ... 로 쪼개져 있다. tar를 디스크에 저장하지 않고
스트리밍으로 풀며, part가 순서대로 오면 최종 파일에 바로 이어 쓴다.

실행: .venv\\Scripts\\python -m src.download [--only VL.zip VS.zip]
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import BinaryIO

from src.config import get_paths

DATASET_KEY = 71667
DOWNLOAD_URL = "https://api.aihub.or.kr/down/0.6/{dataset}.do"
# 이름: (파일키, 대략적인 용량 GB)
FILES: dict[str, tuple[int, float]] = {
    "VL.zip": (521780, 1.89),
    "VS.zip": (521779, 25.74),
}
GB = 1024**3
_CHUNK = 8 * 1024 * 1024
_PART_RE = re.compile(r"^(?P<prefix>.+)\.part(?P<num>\d+)$")


class DownloadError(RuntimeError):
    pass


def is_under_onedrive(path: Path) -> bool:
    resolved = str(Path(path).resolve()).lower()
    for key in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        root = os.environ.get(key)
        if root and resolved.startswith(str(Path(root).resolve()).lower()):
            return True
    return False


def check_free_space(path: Path, need_bytes: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path).free
    if free < need_bytes:
        raise DownloadError(
            f"디스크 공간 부족: 필요 {need_bytes / GB:.1f}GB, 남은 공간 {free / GB:.1f}GB ({path})"
        )


def extract_tar_stream(fileobj: BinaryIO, dest: Path) -> list[Path]:
    """tar 스트림의 파일을 dest 바로 아래에 basename으로 저장한다(tar 안 경로는 버린다).

    <이름>.partN 이 순서대로 오면 dest/<이름>에 바로 이어 쓰고,
    순서가 어긋난 part는 dest/<이름>.partN 으로 따로 저장한다(merge_parts가 마무리).
    """
    dest.mkdir(parents=True, exist_ok=True)
    next_part: dict[str, int] = {}
    written: list[Path] = []
    with tarfile.open(fileobj=fileobj, mode="r|*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = member.name.replace("\\", "/").rsplit("/", 1)[-1]
            if name in ("", ".", ".."):
                continue
            src = tf.extractfile(member)
            if src is None:
                continue
            m = _PART_RE.match(name)
            if m and int(m["num"]) == next_part.get(m["prefix"], 0):
                num = int(m["num"])
                target = dest / m["prefix"]
                mode = "wb" if num == 0 else "ab"
                next_part[m["prefix"]] = num + 1
            else:
                target = dest / name
                mode = "wb"
            with open(target, mode) as out:
                shutil.copyfileobj(src, out, _CHUNK)
            if target not in written:
                written.append(target)
    return written


def merge_parts(directory: Path) -> list[Path]:
    """남아 있는 <이름>.partN 파일을 번호 순서로 <이름> 뒤에 이어 붙이고 지운다."""
    groups: dict[str, list[tuple[int, Path]]] = {}
    for p in directory.iterdir():
        m = _PART_RE.match(p.name)
        if m and p.is_file():
            groups.setdefault(m["prefix"], []).append((int(m["num"]), p))
    merged: list[Path] = []
    for prefix, parts in sorted(groups.items()):
        parts.sort()
        target = directory / prefix
        if not target.exists():
            parts[0][1].replace(target)  # 첫 part는 이름만 바꿔서 복사 없이 시작
            parts = parts[1:]
        with open(target, "ab") as out:
            for _, part in parts:
                with open(part, "rb") as src:
                    shutil.copyfileobj(src, out, _CHUNK)
                part.unlink()
        merged.append(target)
    return merged


def _cleanup_partial(dest: Path, name: str) -> None:
    for p in list(dest.glob(f"{name}.part*")) + [dest / name]:
        p.unlink(missing_ok=True)


def download_file(name: str, filekey: int, dest: Path, api_key: str, session=None) -> Path:
    final = dest / name
    if session is None:
        import requests

        session = requests.Session()
    url = DOWNLOAD_URL.format(dataset=DATASET_KEY)
    with session.get(
        url, params={"fileSn": filekey}, headers={"apikey": api_key}, stream=True, timeout=60
    ) as resp:
        if resp.status_code != 200:
            body = resp.text[:500].replace(api_key, "***")
            raise DownloadError(f"다운로드 실패 (HTTP {resp.status_code}): {body}")
        resp.raw.decode_content = True
        try:
            written = extract_tar_stream(resp.raw, dest)
        except Exception:
            _cleanup_partial(dest, name)
            raise
    merge_parts(dest)
    if not final.exists():
        raise DownloadError(f"{name}이(가) 응답에 없습니다. 받은 파일: {[p.name for p in written]}")
    if not zipfile.is_zipfile(final):
        raise DownloadError(f"{final}이(가) 올바른 zip이 아닙니다. 지우고 다시 받으세요.")
    return final


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AI Hub 꿀벌 질병 데이터(Validation) 다운로드")
    ap.add_argument("--only", nargs="*", choices=list(FILES), default=list(FILES),
                    help="받을 파일(기본: VL.zip VS.zip 순서)")
    args = ap.parse_args(argv)

    paths = get_paths().ensure()
    api_key = os.environ.get("AIHUB_API_KEY")
    if not api_key:
        print(
            "AIHUB_API_KEY 환경 변수가 없습니다.\n"
            'PowerShell에서 [Environment]::SetEnvironmentVariable("AIHUB_API_KEY", "<키>", "User") 를 실행하고 '
            "터미널을 다시 여세요.",
            file=sys.stderr,
        )
        return 2
    if is_under_onedrive(paths.raw):
        print("[경고] 데이터 폴더가 OneDrive 안에 있습니다. "
              "다운로드와 잘라내기가 끝날 때까지 OneDrive 동기화를 일시 중지하세요.")

    for name in args.only:
        filekey, size_gb = FILES[name]
        final = paths.raw / name
        if final.exists() and zipfile.is_zipfile(final):
            print(f"[건너뜀] {name} 이미 있음")
            continue
        try:
            check_free_space(paths.raw, int(size_gb * 1.05 * GB) + GB)
            print(f"[받는 중] {name} (약 {size_gb}GB, 파일키 {filekey}) — 시간이 오래 걸립니다")
            download_file(name, filekey, paths.raw, api_key)
            print(f"[완료] {final}")
        except DownloadError as e:
            print(f"[오류] {e}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `.venv\Scripts\python -m pytest tests/test_download.py -v`
Expected: 10 passed

---

### Task 3: bbox 잘라내기

**Files:**
- Create: `src/crop.py`
- Test: `tests/test_crop.py`

**Interfaces:**
- Consumes: `src.config.CLASSES`, `CLASS_TO_IDX`, `get_paths`
- Produces:
  - `CROP_SIZE = 128`, `MIN_SIDE = 20`
  - `@dataclass Box(class_idx: int, x1: float, y1: float, x2: float, y2: float)`
  - `@dataclass LabelRecord(filename: str, colony_id: str, boxes: list[Box], unknown_categories: list[str])` + 속성 `photo_id: str`(파일명에서 확장자 뺀 것)
  - `parse_label(data: dict) -> LabelRecord`
  - `crop_box(img: PIL.Image.Image, box: Box, size=CROP_SIZE, min_side=MIN_SIDE) -> PIL.Image.Image | None`
  - `build_image_index(zf: zipfile.ZipFile) -> dict[str, str]` (basename → zip 안 경로)
  - `@dataclass CropStats(photos: int, crops: int, skipped: int)`
  - `run_crop(label_zip: Path, image_zip: Path, data_root: Path, limit: int | None = None) -> CropStats`
  - 출력 파일: `<root>/crops/<클래스>/<photo_id>_<NNN>.jpg`, `<root>/splits/crop_records.csv`(열 `crop_path,class_name,photo_id,colony_id`, `crop_path`는 root 기준 상대경로 `crops/<클래스>/<파일>`), `<root>/splits/crop_done.txt`(처리 끝난 photo_id 한 줄씩), `<root>/reports/crop_skipped.csv`(열 `label_file,photo_id,reason,detail`)
  - `main(argv=None) -> int`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_crop.py`:

```python
import csv
import io
import json
import zipfile

from PIL import Image

from src.crop import Box, build_image_index, crop_box, parse_label, run_crop

CATEGORIES = [
    {"id": 0, "name": "유충_정상", "supercategory": "유충"},
    {"id": 1, "name": "유충_응애", "supercategory": "유충"},
    {"id": 2, "name": "유충_석고병", "supercategory": "유충"},
    {"id": 3, "name": "유충_부저병", "supercategory": "유충"},
    {"id": 4, "name": "성충_정상", "supercategory": "성충"},
    {"id": 5, "name": "성충_응애", "supercategory": "성충"},
    {"id": 6, "name": "성충_날개불구바이러스감염증", "supercategory": "성충"},
]


def _label(filename, boxes, colony="001", categories=CATEGORIES):
    return {
        "categories": categories,
        "image": {"id": 0, "width": 200, "height": 100, "filename": filename, "caption": "", "hive": True},
        "annotations": [
            {"id": i, "image_id": 0, "category_id": cid, "bbox": bbox, "area": 0, "state": "", "symptoms": ""}
            for i, (cid, bbox) in enumerate(boxes)
        ],
        "collection": {},
        "colony": {"id": colony},
    }


def test_parse_label_maps_by_category_name_not_raw_id():
    shuffled = [{"id": 10, "name": "성충_응애"}, {"id": 11, "name": "유충_정상"}]
    rec = parse_label(_label("dir/B_001.jpg", [(10, [1, 2, 30, 40]), (11, [0, 0, 25, 25])], categories=shuffled))
    assert rec.photo_id == "B_001"
    assert rec.colony_id == "001"
    assert [b.class_idx for b in rec.boxes] == [5, 0]
    assert rec.boxes[0] == Box(5, 1.0, 2.0, 30.0, 40.0)


def test_parse_label_collects_unknown_categories():
    cats = CATEGORIES + [{"id": 99, "name": "기타"}]
    rec = parse_label(_label("a.jpg", [(99, [0, 0, 30, 30]), (0, [0, 0, 30, 30])], categories=cats))
    assert rec.unknown_categories == ["기타"]
    assert len(rec.boxes) == 1


def test_parse_label_accepts_image_as_list():
    data = _label("a.jpg", [])
    data["image"] = [data["image"]]
    assert parse_label(data).filename == "a.jpg"


def test_crop_box_pads_to_square_and_clamps():
    img = Image.new("RGB", (200, 100), (255, 0, 0))
    out = crop_box(img, Box(0, 150, 10, 260, 60))  # 오른쪽이 이미지 밖
    assert out is not None
    assert out.size == (128, 128)


def test_crop_box_drops_small_boxes():
    img = Image.new("RGB", (200, 100))
    assert crop_box(img, Box(0, 10, 10, 25, 80)) is None  # 폭 15px
    assert crop_box(img, Box(0, 190, 10, 260, 80)) is None  # 잘라낸 뒤 폭 10px


def _jpg_bytes(color):
    buf = io.BytesIO()
    Image.new("RGB", (200, 100), color).save(buf, format="JPEG")
    return buf.getvalue()


def _make_zips(tmp_path):
    label_zip = tmp_path / "VL.zip"
    image_zip = tmp_path / "VS.zip"
    with zipfile.ZipFile(label_zip, "w") as zf:
        zf.writestr("Validation/라벨/B_001.json",
                    json.dumps(_label("B_001.jpg", [(4, [0, 0, 50, 50]), (6, [60, 10, 120, 90]), (1, [0, 0, 5, 5])])))
        zf.writestr("Validation/라벨/B_002.json",
                    json.dumps(_label("B_002.jpg", [(0, [10, 10, 80, 80])], colony="002")))
        zf.writestr("Validation/라벨/B_003.json",
                    json.dumps(_label("B_003.jpg", [(0, [10, 10, 80, 80])])))  # 사진 없음
        zf.writestr("Validation/라벨/broken.json", "{not json")
    with zipfile.ZipFile(image_zip, "w") as zf:
        zf.writestr("Validation/원천/B_001.jpg", _jpg_bytes((255, 0, 0)))
        zf.writestr("Validation/원천/B_002.jpg", _jpg_bytes((0, 255, 0)))
    return label_zip, image_zip


def _read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_build_image_index_uses_basename(tmp_path):
    _, image_zip = _make_zips(tmp_path)
    with zipfile.ZipFile(image_zip) as zf:
        assert build_image_index(zf) == {
            "B_001.jpg": "Validation/원천/B_001.jpg",
            "B_002.jpg": "Validation/원천/B_002.jpg",
        }


def test_run_crop_writes_crops_records_and_skips(tmp_path):
    label_zip, image_zip = _make_zips(tmp_path)
    root = tmp_path / "data"
    stats = run_crop(label_zip, image_zip, root)

    assert stats.crops == 3
    records = _read_csv(root / "splits" / "crop_records.csv")
    assert {r["crop_path"] for r in records} == {
        "crops/성충_정상/B_001_000.jpg",
        "crops/성충_날개불구바이러스감염증/B_001_001.jpg",
        "crops/유충_정상/B_002_000.jpg",
    }
    assert {r["colony_id"] for r in records if r["photo_id"] == "B_002"} == {"002"}
    for r in records:
        with Image.open(root / r["crop_path"]) as im:
            assert im.size == (128, 128)

    reasons = sorted(r["reason"] for r in _read_csv(root / "reports" / "crop_skipped.csv"))
    assert reasons == ["bad_json", "no_image", "small_box"]


def test_run_crop_resume_does_not_duplicate(tmp_path):
    label_zip, image_zip = _make_zips(tmp_path)
    root = tmp_path / "data"
    run_crop(label_zip, image_zip, root, limit=1)
    assert len(_read_csv(root / "splits" / "crop_records.csv")) == 2  # B_001만
    run_crop(label_zip, image_zip, root)
    records = _read_csv(root / "splits" / "crop_records.csv")
    assert len(records) == 3
    assert len({r["crop_path"] for r in records}) == 3
```

- [ ] **Step 2: 테스트가 실패하는지 확인**

Run: `.venv\Scripts\python -m pytest tests/test_crop.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.crop'`

- [ ] **Step 3: 구현**

`src/crop.py`:

```python
"""라벨 JSON의 바운딩박스대로 벌·유충을 잘라 128x128 이미지로 저장한다.

zip은 풀지 않고 안에서 바로 읽는다. 중간에 멈춰도 다시 실행하면
crop_done.txt에 적힌 사진은 건너뛴다.

실행: .venv\\Scripts\\python -m src.crop [--limit N] [--label-zip ...] [--image-zip ...]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import CLASS_TO_IDX, CLASSES, get_paths

CROP_SIZE = 128
MIN_SIDE = 20
RECORD_FIELDS = ["crop_path", "class_name", "photo_id", "colony_id"]
SKIP_FIELDS = ["label_file", "photo_id", "reason", "detail"]
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


@dataclass
class Box:
    class_idx: int
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class LabelRecord:
    filename: str
    colony_id: str
    boxes: list[Box] = field(default_factory=list)
    unknown_categories: list[str] = field(default_factory=list)

    @property
    def photo_id(self) -> str:
        return PurePosixPath(self.filename.replace("\\", "/")).stem


@dataclass
class CropStats:
    photos: int = 0
    crops: int = 0
    skipped: int = 0


def parse_label(data: dict) -> LabelRecord:
    id_to_name = {c["id"]: c["name"] for c in data.get("categories", [])}
    image = data["image"]
    if isinstance(image, list):
        image = image[0]
    colony = data.get("colony") or {}
    rec = LabelRecord(filename=str(image["filename"]), colony_id=str(colony.get("id", "unknown")))
    for ann in data.get("annotations", []):
        name = id_to_name.get(ann["category_id"])
        if name not in CLASS_TO_IDX:
            rec.unknown_categories.append(str(name if name is not None else ann["category_id"]))
            continue
        x1, y1, x2, y2 = (float(v) for v in ann["bbox"])
        rec.boxes.append(Box(CLASS_TO_IDX[name], x1, y1, x2, y2))
    return rec


def crop_box(img: Image.Image, box: Box, size: int = CROP_SIZE, min_side: int = MIN_SIDE) -> Image.Image | None:
    w, h = img.size
    x1 = max(0.0, min(box.x1, box.x2))
    y1 = max(0.0, min(box.y1, box.y2))
    x2 = min(float(w), max(box.x1, box.x2))
    y2 = min(float(h), max(box.y1, box.y2))
    if x2 - x1 < min_side or y2 - y1 < min_side:
        return None
    patch = img.crop((round(x1), round(y1), round(x2), round(y2)))
    return ImageOps.pad(patch, (size, size), color=(0, 0, 0))


def build_image_index(zf: zipfile.ZipFile) -> dict[str, str]:
    index: dict[str, str] = {}
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = PurePosixPath(info.filename).name
        if name.lower().endswith(IMAGE_EXTS):
            index[name] = info.filename
    return index


@contextmanager
def _csv_appender(path: Path, header: list[str]):
    is_new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(header)
        yield writer, f


def run_crop(label_zip: Path, image_zip: Path, data_root: Path, limit: int | None = None) -> CropStats:
    paths = get_paths(data_root).ensure()
    for cls in CLASSES:
        (paths.crops / cls).mkdir(exist_ok=True)
    done_file = paths.splits / "crop_done.txt"
    done = set(done_file.read_text(encoding="utf-8").split()) if done_file.exists() else set()
    stats = CropStats()

    with zipfile.ZipFile(label_zip) as lz, zipfile.ZipFile(image_zip) as iz, \
            _csv_appender(paths.splits / "crop_records.csv", RECORD_FIELDS) as (rec_w, rec_f), \
            _csv_appender(paths.reports / "crop_skipped.csv", SKIP_FIELDS) as (skip_w, skip_f), \
            open(done_file, "a", encoding="utf-8") as done_f:

        def skip(label_name: str, photo_id: str, reason: str, detail: str = "") -> None:
            skip_w.writerow([label_name, photo_id, reason, detail])
            stats.skipped += 1

        def mark_done(photo_id: str) -> None:
            rec_f.flush()
            skip_f.flush()
            done_f.write(photo_id + "\n")
            done_f.flush()
            done.add(photo_id)

        index = build_image_index(iz)
        label_names = sorted(n for n in lz.namelist() if n.lower().endswith(".json"))
        for label_name in label_names:
            if limit is not None and stats.photos >= limit:
                break
            try:
                rec = parse_label(json.loads(lz.read(label_name).decode("utf-8-sig")))
            except (KeyError, ValueError, TypeError, IndexError) as e:
                skip(label_name, "", "bad_json", repr(e)[:200])
                continue
            if rec.photo_id in done:
                continue
            stats.photos += 1
            for cat in rec.unknown_categories:
                skip(label_name, rec.photo_id, "unknown_category", cat)

            member = index.get(PurePosixPath(rec.filename.replace("\\", "/")).name)
            if member is None:
                skip(label_name, rec.photo_id, "no_image", rec.filename)
                mark_done(rec.photo_id)
                continue
            try:
                with Image.open(io.BytesIO(iz.read(member))) as im:
                    img = im.convert("RGB")
            except (UnidentifiedImageError, OSError, zipfile.BadZipFile) as e:
                skip(label_name, rec.photo_id, "bad_image", repr(e)[:200])
                mark_done(rec.photo_id)
                continue

            for i, box in enumerate(rec.boxes):
                patch = crop_box(img, box)
                if patch is None:
                    skip(label_name, rec.photo_id, "small_box", f"{box.x1:.0f},{box.y1:.0f},{box.x2:.0f},{box.y2:.0f}")
                    continue
                cls = CLASSES[box.class_idx]
                rel = PurePosixPath("crops", cls, f"{rec.photo_id}_{i:03d}.jpg")
                patch.save(paths.root / rel, quality=90)
                rec_w.writerow([str(rel), cls, rec.photo_id, rec.colony_id])
                stats.crops += 1
            mark_done(rec.photo_id)

            if stats.photos % 500 == 0:
                print(f"  사진 {stats.photos}장 / crop {stats.crops}개 / 건너뜀 {stats.skipped}건", flush=True)
    return stats


def main(argv: list[str] | None = None) -> int:
    paths = get_paths()
    ap = argparse.ArgumentParser(description="라벨 bbox대로 벌·유충을 잘라낸다")
    ap.add_argument("--label-zip", type=Path, default=paths.raw / "VL.zip")
    ap.add_argument("--image-zip", type=Path, default=paths.raw / "VS.zip")
    ap.add_argument("--limit", type=int, default=None, help="처리할 사진 수(연기 테스트용)")
    args = ap.parse_args(argv)
    for z in (args.label_zip, args.image_zip):
        if not z.exists():
            print(f"[오류] {z} 이(가) 없습니다. 먼저 python -m src.download 를 실행하세요.", file=sys.stderr)
            return 1
    stats = run_crop(args.label_zip, args.image_zip, paths.root, args.limit)
    print(f"[완료] 사진 {stats.photos}장 처리, crop {stats.crops}개 저장, 건너뜀 {stats.skipped}건")
    print(f"       목록: {paths.splits / 'crop_records.csv'} / 건너뜀: {paths.reports / 'crop_skipped.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `.venv\Scripts\python -m pytest tests/test_crop.py -v`
Expected: 8 passed

---

### Task 4: train/val/test 분할

**Files:**
- Create: `src/split.py`
- Test: `tests/test_split.py`

**Interfaces:**
- Consumes: `src.config.CLASSES`, `SPLITS`, `get_paths`; 입력 `splits/crop_records.csv`(Task 3)
- Produces:
  - `RATIOS = (0.6, 0.2, 0.2)`, `TOLERANCE = 0.05`, `DEFAULT_MAX_PER_CLASS = 8000`
  - `split_by_group(df, group_col: str, ratios=RATIOS, seed=42) -> pd.Series` (값: "train"/"val"/"test")
  - `split_by_photo_stratified(df, ratios=RATIOS, seed=42) -> pd.Series`
  - `is_balanced(df, split_col="split", ratios=RATIOS, tol=TOLERANCE) -> bool`
  - `cap_train(df, max_per_class: int, seed=42) -> pd.DataFrame` (넘치는 train 행은 split="unused")
  - `make_splits(records: pd.DataFrame, max_per_class=DEFAULT_MAX_PER_CLASS, seed=42) -> tuple[pd.DataFrame, str]` (방식: "colony" 또는 "photo_stratified")
  - `summarize(df, method: str) -> str`
  - `write_split_files(df, splits_dir: Path) -> dict[str, Path]` — 키 "train","val","test","unused", 값은 `splits_dir/<키>.csv`
  - 출력: `splits/train.csv`, `splits/val.csv`, `splits/test.csv`, `splits/unused.csv`(모두 열 `crop_path,class_name,photo_id,colony_id,split`), `reports/split_summary.txt`
  - `main(argv=None) -> int`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_split.py`:

```python
import pandas as pd

from src.config import CLASSES
from src.split import cap_train, is_balanced, make_splits, split_by_group, write_split_files


def _balanced_records(n_colonies=20, photos_per_colony=5):
    rows = []
    for c in range(n_colonies):
        for p in range(photos_per_colony):
            pid = f"C{c:02d}_P{p}"
            for cls in CLASSES:
                rows.append({"crop_path": f"crops/{cls}/{pid}.jpg", "class_name": cls,
                             "photo_id": pid, "colony_id": f"{c:03d}"})
    return pd.DataFrame(rows)


def _skewed_records():
    # 성충_응애가 벌통 000에만 있음 → 벌통 단위로는 세트 하나에만 들어감
    rows = []
    for c in range(3):
        for p in range(30):
            pid = f"C{c}_P{p}"
            classes = [cls for cls in CLASSES if cls != "성충_응애"]
            if c == 0:
                classes.append("성충_응애")
            for cls in classes:
                rows.append({"crop_path": f"crops/{cls}/{pid}.jpg", "class_name": cls,
                             "photo_id": pid, "colony_id": f"{c:03d}"})
    return pd.DataFrame(rows)


def test_split_by_group_keeps_groups_together_and_hits_ratio():
    df = _balanced_records()
    df["split"] = split_by_group(df, "colony_id")
    assert (df.groupby("colony_id")["split"].nunique() == 1).all()
    counts = df.groupby("split")["colony_id"].nunique().to_dict()
    assert counts == {"train": 12, "val": 4, "test": 4}
    assert is_balanced(df)


def test_make_splits_uses_colony_when_balanced():
    out, method = make_splits(_balanced_records(), max_per_class=10_000)
    assert method == "colony"
    assert (out.groupby("photo_id")["split"].nunique() == 1).all()


def test_make_splits_falls_back_to_photo_stratified():
    out, method = make_splits(_skewed_records(), max_per_class=10_000)
    assert method == "photo_stratified"
    assert (out.groupby("photo_id")["split"].nunique() == 1).all()
    mite = out[out["class_name"] == "성충_응애"]["split"].value_counts().to_dict()
    assert mite == {"train": 18, "val": 6, "test": 6}


def test_is_balanced_false_when_class_missing_from_a_split():
    df = _balanced_records()
    df["split"] = "train"
    assert not is_balanced(df)


def test_cap_train_only_touches_train():
    df = _balanced_records()
    df["split"] = split_by_group(df, "colony_id")
    capped = cap_train(df, max_per_class=10)
    train_counts = capped[capped["split"] == "train"]["class_name"].value_counts()
    assert (train_counts == 10).all()
    for s in ("val", "test"):
        assert (capped["split"] == s).sum() == (df["split"] == s).sum()
    assert (capped["split"] == "unused").sum() == (df["split"] == "train").sum() - 10 * len(CLASSES)


def test_make_splits_is_deterministic_and_dedupes():
    df = _balanced_records()
    doubled = pd.concat([df, df.head(7)], ignore_index=True)  # 이어하기로 생긴 중복 행
    a, _ = make_splits(doubled, seed=1)
    b, _ = make_splits(doubled, seed=1)
    assert len(a) == len(df)
    assert a["split"].tolist() == b["split"].tolist()


def test_write_split_files_one_file_per_split(tmp_path):
    df = _balanced_records()
    df["split"] = split_by_group(df, "colony_id")
    df = cap_train(df, max_per_class=10)
    out = write_split_files(df, tmp_path / "splits")
    assert set(out) == {"train", "val", "test", "unused"}
    for name, path in out.items():
        assert path == tmp_path / "splits" / f"{name}.csv"
        part = pd.read_csv(path, dtype=str)
        assert (part["split"] == name).all()
    assert sum(len(pd.read_csv(p)) for p in out.values()) == len(df)
```

- [ ] **Step 2: 테스트가 실패하는지 확인**

Run: `.venv\Scripts\python -m pytest tests/test_split.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.split'`

- [ ] **Step 3: 구현**

`src/split.py`:

```python
"""crop 목록을 train/val/test(60/20/20)로 나눈다.

같은 사진의 crop은 반드시 같은 세트에 들어간다. 먼저 벌통 단위로 나누고,
클래스별 비율이 ±5%p를 벗어나거나 세트에 빠진 클래스가 있으면
사진 단위 층화 분할로 바꾼다. train에만 클래스당 최대 개수를 적용한다.

실행: .venv\\Scripts\\python -m src.split [--max-per-class 8000] [--seed 42]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CLASSES, SPLITS, get_paths

RATIOS = (0.6, 0.2, 0.2)
TOLERANCE = 0.05
DEFAULT_MAX_PER_CLASS = 8000


def split_by_group(df: pd.DataFrame, group_col: str, ratios=RATIOS, seed: int = 42) -> pd.Series:
    """그룹을 무작위 순서로 돌며, 목표 대비 가장 모자란 세트에 넣는다(행 수 기준)."""
    sizes = df.groupby(group_col).size()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(sizes))
    targets = np.array(ratios, dtype=float) * len(df)
    current = np.zeros(len(ratios))
    mapping: dict = {}
    for i in order:
        group = sizes.index[i]
        k = int(np.argmax(targets - current))
        mapping[group] = SPLITS[k]
        current[k] += sizes.iloc[i]
    return df[group_col].map(mapping)


def split_by_photo_stratified(df: pd.DataFrame, ratios=RATIOS, seed: int = 42) -> pd.Series:
    """사진마다 '그 사진에 있는 가장 희귀한 클래스'를 대표로 정하고, 대표 클래스별로 60/20/20을 자른다."""
    global_counts = df["class_name"].value_counts()
    primary = df.groupby("photo_id")["class_name"].agg(
        lambda s: min(s.unique(), key=lambda c: (global_counts[c], c))
    )
    rng = np.random.default_rng(seed)
    mapping: dict = {}
    for _, photos in primary.groupby(primary):
        ids = photos.index.to_numpy()[rng.permutation(len(photos))]
        n = len(ids)
        n_train = int(round(n * ratios[0]))
        n_val = int(round(n * ratios[1]))
        for j, pid in enumerate(ids):
            mapping[pid] = "train" if j < n_train else ("val" if j < n_train + n_val else "test")
    return df["photo_id"].map(mapping)


def is_balanced(df: pd.DataFrame, split_col: str = "split", ratios=RATIOS, tol: float = TOLERANCE) -> bool:
    table = pd.crosstab(df["class_name"], df[split_col]).reindex(columns=list(SPLITS), fill_value=0)
    if (table == 0).any().any():
        return False
    frac = table.div(table.sum(axis=1), axis=0)
    return bool((frac.sub(np.array(ratios), axis=1).abs() <= tol).all().all())


def cap_train(df: pd.DataFrame, max_per_class: int, seed: int = 42) -> pd.DataFrame:
    df = df.copy()
    rng = np.random.default_rng(seed)
    train = df[df["split"] == "train"]
    for cls in sorted(train["class_name"].unique()):
        idx = train.index[train["class_name"] == cls].to_numpy()
        if len(idx) > max_per_class:
            drop = rng.choice(idx, size=len(idx) - max_per_class, replace=False)
            df.loc[drop, "split"] = "unused"
    return df


def make_splits(records: pd.DataFrame, max_per_class: int = DEFAULT_MAX_PER_CLASS,
                seed: int = 42) -> tuple[pd.DataFrame, str]:
    df = records.drop_duplicates("crop_path").reset_index(drop=True).copy()
    df["colony_id"] = df["colony_id"].astype(str)
    df["photo_id"] = df["photo_id"].astype(str)
    df["split"] = split_by_group(df, "colony_id", seed=seed)
    method = "colony"
    if not is_balanced(df):
        df["split"] = split_by_photo_stratified(df, seed=seed)
        method = "photo_stratified"
    df = cap_train(df, max_per_class, seed=seed)
    return df, method


def summarize(df: pd.DataFrame, method: str) -> str:
    table = pd.crosstab(df["class_name"], df["split"]).reindex(
        index=CLASSES, columns=[*SPLITS, "unused"], fill_value=0
    )
    lines = [f"분할 방식: {'벌통 단위' if method == 'colony' else '사진 단위 층화'} ({method})"]
    if method == "photo_stratified":
        lines.append("벌통 단위 분할에서 클래스 비율이 ±5%p를 벗어나거나 빠진 클래스가 있어 사진 단위 층화 분할로 바꿨습니다.")
    lines.append(f"벌통 {df['colony_id'].nunique()}개, 사진 {df['photo_id'].nunique()}장, crop {len(df)}개")
    lines.append("unused = train 클래스당 최대 개수를 넘어 학습에서 뺀 crop")
    lines.append("")
    lines.append(table.to_string())
    return "\n".join(lines)


def write_split_files(df: pd.DataFrame, splits_dir: Path) -> dict[str, Path]:
    """세트마다 CSV 파일을 따로 만든다. 학습 코드가 test.csv를 열 일이 없게 하려는 것이다."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name in (*SPLITS, "unused"):
        path = splits_dir / f"{name}.csv"
        df[df["split"] == name].to_csv(path, index=False, encoding="utf-8")
        out[name] = path
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="crop을 train/val/test로 나눈다")
    ap.add_argument("--max-per-class", type=int, default=DEFAULT_MAX_PER_CLASS)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    paths = get_paths().ensure()
    records_csv = paths.splits / "crop_records.csv"
    if not records_csv.exists():
        print(f"[오류] {records_csv} 이(가) 없습니다. 먼저 python -m src.crop 을 실행하세요.", file=sys.stderr)
        return 1
    records = pd.read_csv(records_csv, dtype=str)
    df, method = make_splits(records, args.max_per_class, args.seed)
    write_split_files(df, paths.splits)
    summary = summarize(df, method)
    (paths.reports / "split_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `.venv\Scripts\python -m pytest tests/test_split.py -v`
Expected: 7 passed

---

### Task 5: PyTorch Dataset과 변환

**Files:**
- Create: `src/dataset.py`, `tests/conftest.py`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `src.config.CLASS_TO_IDX`, `NUM_CLASSES`; 입력 `splits/<세트>.csv`(Task 4)
- Produces:
  - `INPUT_SIZE = 112`
  - `class PadToSquare` — `__call__(img: PIL.Image) -> PIL.Image`
  - `build_transforms(train: bool, size: int = INPUT_SIZE) -> torchvision.transforms.Compose`
  - `class BeeCropDataset(csv_path: Path, data_root: Path, transform=None, limit: int | None = None)` — 한 세트의 CSV(`splits/train.csv` 등)를 통째로 읽는다. `__getitem__` → `(Tensor[3,size,size], int)`, 속성 `labels: list[int]`
  - `class_weights(labels: list[int], num_classes: int = NUM_CLASSES) -> torch.Tensor`
  - fixture `fake_crops(tmp_path, monkeypatch) -> Path`: 가짜 데이터 루트를 만들고 `BEE_DATA_DIR`로 지정한다. 클래스마다 train 4장, val 2장, test 2장(32×24 컬러 jpg)과 `splits/train.csv`, `splits/val.csv`, `splits/test.csv`가 있다.

- [ ] **Step 1: fixture와 실패하는 테스트 작성**

`tests/conftest.py`:

```python
import pandas as pd
import pytest
from PIL import Image

from src.config import CLASSES


@pytest.fixture
def fake_crops(tmp_path, monkeypatch):
    root = tmp_path / "data"
    rows = []
    per_split = {"train": 4, "val": 2, "test": 2}
    for ci, cls in enumerate(CLASSES):
        (root / "crops" / cls).mkdir(parents=True, exist_ok=True)
        for split, n in per_split.items():
            for k in range(n):
                rel = f"crops/{cls}/{split}_{k}.jpg"
                Image.new("RGB", (32, 24), (ci * 35, 255 - ci * 30, k * 40)).save(root / rel)
                rows.append({"crop_path": rel, "class_name": cls, "photo_id": f"{cls}_{split}_{k}",
                             "colony_id": "001", "split": split})
    (root / "splits").mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    for split in per_split:
        df[df["split"] == split].to_csv(root / "splits" / f"{split}.csv", index=False, encoding="utf-8")
    monkeypatch.setenv("BEE_DATA_DIR", str(root))
    return root
```

`tests/test_dataset.py`:

```python
import torch
from PIL import Image

from src.dataset import BeeCropDataset, PadToSquare, build_transforms, class_weights


def test_pad_to_square():
    out = PadToSquare()(Image.new("RGB", (40, 10)))
    assert out.size == (40, 40)


def test_dataset_reads_one_split_file_and_returns_tensors(fake_crops):
    ds = BeeCropDataset(fake_crops / "splits" / "train.csv", fake_crops, build_transforms(True))
    assert len(ds) == 7 * 4
    x, y = ds[0]
    assert x.shape == (3, 112, 112)
    assert isinstance(y, int) and 0 <= y < 7
    val = BeeCropDataset(fake_crops / "splits" / "val.csv", fake_crops, build_transforms(False))
    assert len(val) == 7 * 2


def test_dataset_limit(fake_crops):
    ds = BeeCropDataset(fake_crops / "splits" / "train.csv", fake_crops, build_transforms(False), limit=5)
    assert len(ds) == 5


def test_eval_transform_is_deterministic():
    img = Image.new("RGB", (50, 30), (10, 200, 30))
    tf = build_transforms(False)
    assert torch.equal(tf(img), tf(img))


def test_class_weights_inverse_frequency():
    w = class_weights([0, 0, 0, 1], num_classes=3)
    assert w[2] == 0
    assert torch.isclose(w[1], 3 * w[0])
    assert torch.isclose(w[0] * 3 + w[1] * 1, torch.tensor(4.0))
```

- [ ] **Step 2: 테스트가 실패하는지 확인**

Run: `.venv\Scripts\python -m pytest tests/test_dataset.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.dataset'`

- [ ] **Step 3: 구현**

`src/dataset.py`:

```python
"""crop 이미지를 읽는 PyTorch Dataset과 이미지 변환."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T

from src.config import CLASS_TO_IDX, NUM_CLASSES

INPUT_SIZE = 112
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PadToSquare:
    """긴 변에 맞춰 검정 여백을 넣어 정사각형으로 만든다(predict에서 임의 크기 입력용)."""

    def __call__(self, img: Image.Image) -> Image.Image:
        side = max(img.size)
        return ImageOps.pad(img, (side, side), color=(0, 0, 0))


def build_transforms(train: bool, size: int = INPUT_SIZE) -> T.Compose:
    ops: list = [PadToSquare(), T.Resize((size, size))]
    if train:
        ops += [
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(20),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    ops += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(ops)


class BeeCropDataset(Dataset):
    """한 세트의 CSV(예: splits/train.csv)에 적힌 crop 이미지와 정답 번호를 하나씩 꺼내 준다."""

    def __init__(self, csv_path: Path, data_root: Path, transform=None, limit: int | None = None):
        df = pd.read_csv(csv_path, dtype=str)
        if limit is not None and limit < len(df):
            # 연기 테스트용: 일부만 무작위로 뽑는다(항상 같은 결과가 나오게 42로 고정)
            df = df.sample(n=limit, random_state=42).reset_index(drop=True)
        self.data_root = Path(data_root)
        self.paths: list[str] = df["crop_path"].tolist()
        self.labels: list[int] = [CLASS_TO_IDX[c] for c in df["class_name"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.data_root / self.paths[i]) as im:
            img = im.convert("RGB")
        x = self.transform(img) if self.transform is not None else T.functional.to_tensor(img)
        return x, self.labels[i]


def class_weights(labels: list[int], num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """w_c = N / (K * n_c). 데이터에 없는 클래스는 0."""
    counts = torch.bincount(torch.as_tensor(labels, dtype=torch.long), minlength=num_classes).float()
    weights = torch.zeros(num_classes)
    present = counts > 0
    weights[present] = counts.sum() / (present.sum() * counts[present])
    return weights
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `.venv\Scripts\python -m pytest tests/test_dataset.py -v`
Expected: 5 passed

---

### Task 6: 모델 학습

**Files:**
- Create: `src/train.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `src.config.CLASSES`, `NUM_CLASSES`, `get_paths`; `src.dataset.BeeCropDataset`, `build_transforms`, `class_weights`, `INPUT_SIZE`; fixture `fake_crops`
- Produces:
  - `build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module`
  - `set_backbone_trainable(model: nn.Module, trainable: bool) -> None`
  - `phase_for_epoch(epoch: int, epochs_head: int) -> str` ("head" / "finetune")
  - `train_one_epoch(model, loader, criterion, optimizer) -> float`
  - `disease_recall_mean(y_true: list[int], y_pred: list[int], class_names: list[str] = CLASSES) -> float` — 이름이 `_정상`으로 끝나지 않는 클래스 중 y_true에 나온 클래스들의 재현율 평균(없으면 0.0)
  - `evaluate_loader(model, loader, criterion) -> dict` (키 `loss`, `acc`, `macro_f1`, `disease_recall`)
  - `append_scoreboard(path: Path, row: dict) -> None` — 열 순서 `SCOREBOARD_FIELDS = ["timestamp","stage","model","input_size","epochs_run","best_epoch","accuracy","macro_f1","disease_recall","note"]`, 파일이 없으면 헤더부터 쓴다
  - `load_trained_model(path: Path) -> tuple[nn.Module, int]` (eval 모드 모델, input_size)
  - 체크포인트 `models/best.pt`: `{"model", "classes", "input_size", "epoch", "val"}`; `models/last.pt`: 여기에 `"optimizer", "phase", "best_score", "no_improve"` 추가 (best_score = 지금까지 최고 val 질병 재현율 평균)
  - 로그 `reports/train_log.csv`: 열 `epoch,phase,train_loss,val_loss,val_acc,val_macro_f1,val_disease_recall,seconds`
  - 학습이 끝나면 `<root>/scoreboard.csv`에 stage=val 한 줄 추가(best.pt의 val 지표)
  - `train.py`는 `splits/train.csv`, `splits/val.csv`만 연다. `test.csv`는 열지 않는다.
  - `main(argv=None) -> int`, 옵션 `--epochs-head 3 --epochs-finetune 10 --batch-size 64 --lr-head 1e-3 --lr-finetune 1e-4 --patience 3 --workers 2 --input-size 112 --limit N --resume --no-pretrained`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_train.py`:

```python
import csv

import torch

from src import train
from src.train import (
    append_scoreboard,
    build_model,
    disease_recall_mean,
    load_trained_model,
    phase_for_epoch,
    set_backbone_trainable,
)

FAST = ["--epochs-head", "1", "--epochs-finetune", "1", "--batch-size", "8",
        "--workers", "0", "--no-pretrained"]


def test_build_model_outputs_7_classes():
    model = build_model(pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 3, 112, 112)).shape == (2, 7)


def test_set_backbone_trainable():
    model = build_model(pretrained=False)
    set_backbone_trainable(model, False)
    assert not any(p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())
    set_backbone_trainable(model, True)
    assert all(p.requires_grad for p in model.features.parameters())


def test_phase_for_epoch():
    assert [phase_for_epoch(e, 2) for e in range(4)] == ["head", "head", "finetune", "finetune"]


def test_disease_recall_mean_ignores_normal_classes():
    names = ["유충_정상", "유충_응애", "성충_정상", "성충_응애"]
    # 질병: 유충_응애(1) 재현율 1/2, 성충_응애(3) 재현율 1/1 → 평균 0.75. 정상 클래스는 계산에서 뺀다.
    y_true = [0, 0, 1, 1, 3, 2]
    y_pred = [1, 1, 1, 0, 3, 3]
    assert abs(disease_recall_mean(y_true, y_pred, names) - 0.75) < 1e-9
    assert disease_recall_mean([0, 2], [0, 2], names) == 0.0  # 질병이 하나도 없으면 0


def test_append_scoreboard_writes_header_once(tmp_path):
    path = tmp_path / "scoreboard.csv"
    append_scoreboard(path, {"stage": "val", "model": "m", "disease_recall": 0.5})
    append_scoreboard(path, {"stage": "test", "model": "m", "disease_recall": 0.4})
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["stage"] for r in rows] == ["val", "test"]
    assert rows[0]["timestamp"] != ""
    assert list(rows[0]) == train.SCOREBOARD_FIELDS


def _log_rows(root):
    with open(root / "reports" / "train_log.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_main_trains_saves_resumes_and_never_opens_test(fake_crops):
    (fake_crops / "splits" / "test.csv").unlink()  # test.csv가 없어도 학습은 돌아가야 한다
    assert train.main(FAST) == 0
    assert (fake_crops / "models" / "best.pt").exists()
    assert (fake_crops / "models" / "last.pt").exists()
    rows = _log_rows(fake_crops)
    assert [r["phase"] for r in rows] == ["head", "finetune"]
    assert "val_disease_recall" in rows[0]

    resumed = FAST.copy()
    resumed[resumed.index("--epochs-finetune") + 1] = "2"
    assert train.main(resumed + ["--resume"]) == 0
    rows = _log_rows(fake_crops)
    assert [r["epoch"] for r in rows] == ["0", "1", "2"]

    with open(fake_crops / "scoreboard.csv", encoding="utf-8-sig", newline="") as f:
        board = list(csv.DictReader(f))
    assert [r["stage"] for r in board] == ["val", "val"]  # 학습 두 번 → 두 줄

    model, size = load_trained_model(fake_crops / "models" / "best.pt")
    assert size == 112
    assert not model.training


def test_main_without_splits_returns_1(tmp_path, monkeypatch):
    monkeypatch.setenv("BEE_DATA_DIR", str(tmp_path))
    assert train.main(FAST) == 1
```

- [ ] **Step 2: 테스트가 실패하는지 확인**

Run: `.venv\Scripts\python -m pytest tests/test_train.py -v`
Expected: FAIL — `ImportError: cannot import name 'train' from 'src'`

- [ ] **Step 3: 구현**

`src/train.py`:

```python
"""MobileNetV3-Small을 CPU에서 2단계로 미세조정한다.

1단계(head): 이미 똑똑한 앞부분(백본)은 그대로 두고, 마지막 판단 부분(분류층)만 학습한다.
2단계(finetune): 전체를 아주 조금씩(낮은 학습률) 고친다.
가장 중요하게 보는 점수는 '질병 재현율 평균'이다(병든 벌을 놓치지 않는 비율).
이 점수가 patience번 연속 오르지 않으면 멈춘다.
이 파일은 train.csv, val.csv만 연다. test.csv는 최종 판정 전까지 열지 않는다.

실행(백그라운드 권장): .venv\\Scripts\\python -m src.train [--resume]
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from src.config import CLASSES, NUM_CLASSES, get_paths
from src.dataset import INPUT_SIZE, BeeCropDataset, build_transforms, class_weights

SEED = 42
MODEL_NAME = "mobilenet_v3_small"
LOG_FIELDS = ["epoch", "phase", "train_loss", "val_loss", "val_acc", "val_macro_f1", "val_disease_recall", "seconds"]
SCOREBOARD_FIELDS = ["timestamp", "stage", "model", "input_size", "epochs_run", "best_epoch",
                     "accuracy", "macro_f1", "disease_recall", "note"]


def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for p in model.features.parameters():
        p.requires_grad = trainable


def phase_for_epoch(epoch: int, epochs_head: int) -> str:
    return "head" if epoch < epochs_head else "finetune"


def _make_optimizer(model: nn.Module, lr: float) -> torch.optim.Optimizer:
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)


def train_one_epoch(model, loader, criterion, optimizer) -> float:
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1)


def disease_recall_mean(y_true: list[int], y_pred: list[int], class_names: list[str] = CLASSES) -> float:
    """질병 클래스마다 '실제 그 질병인 것 중 맞힌 비율(재현율)'을 구해 평균 낸다.

    이름이 '_정상'으로 끝나는 클래스는 뺀다. 정답에 한 번도 안 나온 질병도 뺀다.
    """
    recalls = []
    for idx, name in enumerate(class_names):
        if name.endswith("_정상"):
            continue
        total = sum(1 for t in y_true if t == idx)
        if total == 0:
            continue
        hit = sum(1 for t, p in zip(y_true, y_pred) if t == idx and p == idx)
        recalls.append(hit / total)
    return sum(recalls) / len(recalls) if recalls else 0.0


@torch.no_grad()
def evaluate_loader(model, loader, criterion) -> dict:
    model.eval()
    total = 0.0
    ys: list[int] = []
    preds: list[int] = []
    for x, y in loader:
        out = model(x)
        total += criterion(out, y).item() * len(y)
        ys += y.tolist()
        preds += out.argmax(1).tolist()
    n = max(len(ys), 1)
    acc = sum(int(a == b) for a, b in zip(ys, preds)) / n
    f1 = f1_score(ys, preds, labels=sorted(set(ys)), average="macro", zero_division=0) if ys else 0.0
    return {"loss": total / n, "acc": acc, "macro_f1": float(f1), "disease_recall": disease_recall_mean(ys, preds)}


def append_scoreboard(path: Path, row: dict) -> None:
    """scoreboard.csv에 결과 한 줄을 덧붙인다. 파일이 없으면 제목 줄부터 쓴다."""
    is_new = not path.exists() or path.stat().st_size == 0
    full = {"timestamp": datetime.now().isoformat(timespec="seconds"), **row}
    with open(path, "a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SCOREBOARD_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({k: full.get(k, "") for k in SCOREBOARD_FIELDS})


def load_trained_model(path: Path) -> tuple[nn.Module, int]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, int(ckpt.get("input_size", INPUT_SIZE))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="꿀벌 질병 분류기 학습(CPU)")
    ap.add_argument("--epochs-head", type=int, default=3)
    ap.add_argument("--epochs-finetune", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-finetune", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--input-size", type=int, default=INPUT_SIZE)
    ap.add_argument("--limit", type=int, default=None, help="세트당 사용할 crop 수(연기 테스트용)")
    ap.add_argument("--resume", action="store_true", help="models/last.pt에서 이어서 학습")
    ap.add_argument("--no-pretrained", action="store_true", help="사전학습 가중치 없이(테스트용)")
    args = ap.parse_args(argv)

    torch.manual_seed(SEED)
    paths = get_paths().ensure()
    train_csv, val_csv = paths.splits / "train.csv", paths.splits / "val.csv"
    for p in (train_csv, val_csv):
        if not p.exists():
            print(f"[오류] {p} 이(가) 없습니다. 먼저 python -m src.split 을 실행하세요.", file=sys.stderr)
            return 1

    train_ds = BeeCropDataset(train_csv, paths.root, build_transforms(True, args.input_size), args.limit)
    val_ds = BeeCropDataset(val_csv, paths.root, build_transforms(False, args.input_size), args.limit)
    if len(train_ds) == 0 or len(val_ds) == 0:
        print("[오류] train 또는 val 세트가 비어 있습니다.", file=sys.stderr)
        return 1
    loader_kw = {"batch_size": args.batch_size, "num_workers": args.workers,
                 "persistent_workers": args.workers > 0}
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    model = build_model(pretrained=not args.no_pretrained)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_ds.labels))
    val_criterion = nn.CrossEntropyLoss()

    last_path, best_path = paths.models / "last.pt", paths.models / "best.pt"
    start_epoch, best_score, no_improve = 0, -1.0, 0
    resume_state = None
    if args.resume and last_path.exists():
        resume_state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(resume_state["model"])
        start_epoch = resume_state["epoch"] + 1
        best_score = resume_state["best_score"]
        no_improve = resume_state["no_improve"]
        print(f"[이어하기] epoch {start_epoch}부터, 지금까지 최고 val 질병 재현율 평균 {best_score:.4f}")

    total_epochs = args.epochs_head + args.epochs_finetune
    log_path = paths.reports / "train_log.csv"
    append_log = args.resume and log_path.exists()
    optimizer = None
    current_phase = None
    epochs_run = start_epoch  # 지금까지 끝낸 epoch 수(이어하기면 이전 학습분 포함)
    print(f"train {len(train_ds)}개, val {len(val_ds)}개, 총 {total_epochs} epoch")

    with open(log_path, "a" if append_log else "w", newline="", encoding="utf-8") as lf:
        log = csv.writer(lf)
        if not append_log:
            log.writerow(LOG_FIELDS)
        for epoch in range(start_epoch, total_epochs):
            phase = phase_for_epoch(epoch, args.epochs_head)
            if phase != current_phase:
                set_backbone_trainable(model, phase == "finetune")
                optimizer = _make_optimizer(model, args.lr_head if phase == "head" else args.lr_finetune)
                same_phase_resume = resume_state is not None and resume_state.get("phase") == phase
                if same_phase_resume:
                    optimizer.load_state_dict(resume_state["optimizer"])
                elif phase == "finetune":
                    no_improve = 0
                resume_state = None
                current_phase = phase

            t0 = time.time()
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
            val = evaluate_loader(model, val_loader, val_criterion)
            secs = time.time() - t0
            epochs_run = epoch + 1
            log.writerow([epoch, phase, f"{train_loss:.4f}", f"{val['loss']:.4f}", f"{val['acc']:.4f}",
                          f"{val['macro_f1']:.4f}", f"{val['disease_recall']:.4f}", f"{secs:.0f}"])
            lf.flush()
            print(f"epoch {epoch} [{phase}] train_loss {train_loss:.4f} | val 정확도 {val['acc']:.4f} "
                  f"macro F1 {val['macro_f1']:.4f} 질병 재현율 평균 {val['disease_recall']:.4f} | {secs:.0f}초",
                  flush=True)

            # 1순위 지표(질병 재현율 평균)가 지금까지 중 가장 좋으면 best.pt로 저장한다
            if val["disease_recall"] > best_score:
                best_score = val["disease_recall"]
                no_improve = 0
                torch.save({"model": model.state_dict(), "classes": CLASSES, "input_size": args.input_size,
                            "epoch": epoch, "val": val}, best_path)
            elif phase == "finetune":
                no_improve += 1
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                        "phase": phase, "best_score": best_score, "no_improve": no_improve,
                        "classes": CLASSES, "input_size": args.input_size}, last_path)
            if phase == "finetune" and no_improve >= args.patience:
                print(f"[조기 종료] val 질병 재현율 평균이 {args.patience} epoch 연속 오르지 않았습니다.")
                break

    if best_path.exists():
        best = torch.load(best_path, map_location="cpu", weights_only=False)
        append_scoreboard(paths.root / "scoreboard.csv", {
            "stage": "val", "model": MODEL_NAME, "input_size": args.input_size,
            "epochs_run": epochs_run, "best_epoch": best["epoch"],
            "accuracy": f"{best['val']['acc']:.4f}", "macro_f1": f"{best['val']['macro_f1']:.4f}",
            "disease_recall": f"{best['val']['disease_recall']:.4f}",
            "note": f"train {len(train_ds)}개, val {len(val_ds)}개",
        })
    print(f"[완료] 최고 val 질병 재현율 평균 {best_score:.4f} → {best_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `.venv\Scripts\python -m pytest tests/test_train.py -v`
Expected: 7 passed (CPU에서 1분 안팎)

---

### Task 7: test 세트 최종 평가

**Files:**
- Create: `src/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `src.config.CLASSES`, `get_paths`; `src.dataset.BeeCropDataset`, `build_transforms`; `src.train.build_model`, `load_trained_model`, `disease_recall_mean`, `append_scoreboard`, `MODEL_NAME`; fixture `fake_crops`
- Produces:
  - `compute_metrics(y_true: list[int], y_pred: list[int], class_names: list[str] = CLASSES) -> dict` (키 `accuracy`, `macro_f1`, `disease_recall`, `per_class`(리스트: `class, precision, recall, f1, support`), `confusion_matrix`(리스트의 리스트))
  - 읽는 파일: `splits/test.csv`. 끝나면 `<root>/scoreboard.csv`에 stage=test 한 줄 추가.
  - **이 스크립트는 사용자가 "최종 판정"이라고 말하기 전에는 실제 데이터로 실행하지 않는다**(테스트의 가짜 데이터는 예외).
  - `save_confusion_png(cm: list[list[int]], class_names: list[str], path: Path) -> None`
  - 출력: `reports/test_metrics.json`, `reports/test_per_class.csv`, `reports/confusion_matrix.csv`, `reports/confusion_matrix.png`
  - `main(argv=None) -> int`, 옵션 `--model PATH --batch-size 128 --force`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_evaluate.py`:

```python
import csv
import json

import torch

from src import evaluate
from src.config import CLASSES
from src.evaluate import compute_metrics
from src.train import build_model


def test_compute_metrics_known_values():
    names = ["유충_정상", "유충_응애", "유충_석고병"]
    m = compute_metrics([0, 0, 1, 1], [0, 1, 1, 1], class_names=names)
    assert m["accuracy"] == 0.75
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [0, 0, 0]]
    a, b, c = m["per_class"]
    assert a["recall"] == 0.5 and a["precision"] == 1.0
    assert b["recall"] == 1.0 and c["support"] == 0
    # macro F1은 실제로 나온 클래스(0, 1)만 평균: (0.6667 + 0.8) / 2
    assert abs(m["macro_f1"] - (2 / 3 + 0.8) / 2) < 1e-6
    # 질병 재현율 평균: 정상(0) 제외, 정답에 나온 질병은 유충_응애(1)뿐 → 1.0
    assert m["disease_recall"] == 1.0


def _save_random_checkpoint(root):
    (root / "models").mkdir(parents=True, exist_ok=True)
    model = build_model(pretrained=False)
    torch.save({"model": model.state_dict(), "classes": CLASSES, "input_size": 112, "epoch": 0, "val": {}},
               root / "models" / "best.pt")


def test_main_writes_reports_once(fake_crops):
    _save_random_checkpoint(fake_crops)
    assert evaluate.main(["--batch-size", "8"]) == 0
    reports = fake_crops / "reports"
    for name in ("test_metrics.json", "test_per_class.csv", "confusion_matrix.csv", "confusion_matrix.png"):
        assert (reports / name).exists(), name
    metrics = json.loads((reports / "test_metrics.json").read_text(encoding="utf-8"))
    assert sum(r["support"] for r in metrics["per_class"]) == 7 * 2
    assert 0.0 <= metrics["disease_recall"] <= 1.0
    with open(fake_crops / "scoreboard.csv", encoding="utf-8-sig", newline="") as f:
        board = list(csv.DictReader(f))
    assert [r["stage"] for r in board] == ["test"]

    assert evaluate.main(["--batch-size", "8"]) == 1  # test는 한 번만
    assert evaluate.main(["--batch-size", "8", "--force"]) == 0


def test_main_without_model_returns_1(fake_crops):
    assert evaluate.main([]) == 1
```

- [ ] **Step 2: 테스트가 실패하는지 확인**

Run: `.venv\Scripts\python -m pytest tests/test_evaluate.py -v`
Expected: FAIL — `ImportError: cannot import name 'evaluate' from 'src'`

- [ ] **Step 3: 구현**

`src/evaluate.py`:

```python
"""test 세트로 최종 성능을 한 번 잰다(최종 판정).

사용자가 "최종 판정"이라고 말하기 전에는 실제 데이터로 실행하지 않는다.
결과가 이미 있으면 --force 없이는 다시 돌지 않는다. test 점수를 여러 번 보면서
모델을 고르면, 시험 문제를 미리 보고 공부한 것처럼 점수가 부풀려지기 때문이다.

실행: .venv\\Scripts\\python -m src.evaluate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from src.config import CLASSES, get_paths
from src.dataset import BeeCropDataset, build_transforms
from src.train import MODEL_NAME, append_scoreboard, disease_recall_mean, load_trained_model


def compute_metrics(y_true: list[int], y_pred: list[int], class_names: list[str] = CLASSES) -> dict:
    labels = list(range(len(class_names)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    present = sorted(set(y_true))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "disease_recall": disease_recall_mean(y_true, y_pred, class_names),
        "per_class": [
            {"class": c, "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, c in enumerate(class_names)
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def save_confusion_png(cm: list[list[int]], class_names: list[str], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("예측")
    ax.set_ylabel("정답")
    vmax = max((max(row) for row in cm), default=0)
    for i, row in enumerate(cm):
        for j, v in enumerate(row):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > vmax / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    paths = get_paths()
    ap = argparse.ArgumentParser(description="test 세트 최종 평가(한 번만)")
    ap.add_argument("--model", type=Path, default=paths.models / "best.pt")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--force", action="store_true", help="이미 있는 평가 결과를 덮어쓴다")
    args = ap.parse_args(argv)

    paths.ensure()
    metrics_path = paths.reports / "test_metrics.json"
    if metrics_path.exists() and not args.force:
        print(f"[중단] {metrics_path} 이(가) 이미 있습니다. test 세트는 한 번만 평가합니다. "
              "정말 다시 하려면 --force 를 붙이세요.", file=sys.stderr)
        return 1
    if not args.model.exists():
        print(f"[오류] 모델 {args.model} 이(가) 없습니다. 먼저 python -m src.train 을 실행하세요.", file=sys.stderr)
        return 1

    model, input_size = load_trained_model(args.model)
    ds = BeeCropDataset(paths.splits / "test.csv", paths.root, build_transforms(False, input_size))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    y_pred: list[int] = []
    with torch.no_grad():
        for x, _ in loader:
            y_pred += model(x).argmax(1).tolist()
    metrics = compute_metrics(ds.labels, y_pred)

    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(metrics["per_class"]).to_csv(paths.reports / "test_per_class.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metrics["confusion_matrix"], index=CLASSES, columns=CLASSES).to_csv(
        paths.reports / "confusion_matrix.csv", encoding="utf-8-sig")
    save_confusion_png(metrics["confusion_matrix"], CLASSES, paths.reports / "confusion_matrix.png")
    append_scoreboard(paths.root / "scoreboard.csv", {
        "stage": "test", "model": MODEL_NAME, "input_size": input_size,
        "accuracy": f"{metrics['accuracy']:.4f}", "macro_f1": f"{metrics['macro_f1']:.4f}",
        "disease_recall": f"{metrics['disease_recall']:.4f}", "note": f"최종 판정, test {len(ds)}개",
    })

    print(f"test {len(ds)}개 | 질병 재현율 평균 {metrics['disease_recall']:.4f} | "
          f"정확도 {metrics['accuracy']:.4f} | macro F1 {metrics['macro_f1']:.4f}")
    for row in metrics["per_class"]:
        print(f"  {row['class']:<20} 정밀도 {row['precision']:.3f} 재현율 {row['recall']:.3f} "
              f"F1 {row['f1']:.3f} (n={row['support']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `.venv\Scripts\python -m pytest tests/test_evaluate.py -v`
Expected: 3 passed

---

### Task 8: 새 이미지 예측

**Files:**
- Create: `src/predict.py`
- Test: `tests/test_predict.py`

**Interfaces:**
- Consumes: `src.config.CLASSES`, `get_paths`; `src.dataset.build_transforms`; `src.train.build_model`, `load_trained_model`
- Produces:
  - `collect_images(inp: Path) -> list[Path]`
  - `predict_images(model, images: list[Path], input_size: int, batch_size: int = 32) -> list[tuple[Path, int, list[float]]]` (읽을 수 없는 파일은 경고 후 건너뜀)
  - `write_predictions(results, out_csv: Path) -> None` (열 `file,pred_class,p_<클래스>…`)
  - `sort_into_folders(results, out_dir: Path) -> None` (`out_dir/<클래스>/`로 복사, 이름이 겹치면 `_1`, `_2` 붙임)
  - `main(argv=None) -> int`, 사용: `python -m src.predict <파일|폴더> [--model PATH] [--out CSV] [--sort DIR]`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_predict.py`:

```python
import csv

import torch
from PIL import Image

from src import predict
from src.config import CLASSES
from src.predict import collect_images, predict_images, sort_into_folders
from src.train import build_model


def _images(tmp_path):
    folder = tmp_path / "in"
    (folder / "sub").mkdir(parents=True)
    Image.new("RGB", (60, 40), (200, 10, 10)).save(folder / "a.jpg")
    Image.new("RGB", (30, 90), (10, 200, 10)).save(folder / "sub" / "a.png")
    (folder / "notes.txt").write_text("이미지 아님", encoding="utf-8")
    (folder / "broken.jpg").write_bytes(b"not an image")
    return folder


def test_collect_images(tmp_path):
    folder = _images(tmp_path)
    names = sorted(p.name for p in collect_images(folder))
    assert names == ["a.jpg", "a.png", "broken.jpg"]
    assert collect_images(folder / "a.jpg") == [folder / "a.jpg"]


def test_predict_images_skips_broken_and_probs_sum_to_one(tmp_path):
    folder = _images(tmp_path)
    model = build_model(pretrained=False).eval()
    results = predict_images(model, collect_images(folder), 112, batch_size=2)
    assert sorted(p.name for p, _, _ in results) == ["a.jpg", "a.png"]
    for _, idx, probs in results:
        assert 0 <= idx < 7
        assert abs(sum(probs) - 1) < 1e-4


def test_sort_into_folders_handles_name_collisions(tmp_path):
    folder = _images(tmp_path)
    results = [(folder / "a.jpg", 2, [0.0] * 7), (folder / "sub" / "a.png", 2, [0.0] * 7),
               (folder / "a.jpg", 2, [0.0] * 7)]
    sort_into_folders(results, tmp_path / "sorted")
    names = sorted(p.name for p in (tmp_path / "sorted" / CLASSES[2]).iterdir())
    assert names == ["a.jpg", "a.png", "a_1.jpg"]


def test_main_writes_csv_and_sorts(tmp_path, monkeypatch):
    monkeypatch.setenv("BEE_DATA_DIR", str(tmp_path / "data"))
    folder = _images(tmp_path)
    model_path = tmp_path / "m.pt"
    torch.save({"model": build_model(pretrained=False).state_dict(), "classes": CLASSES, "input_size": 112},
               model_path)
    out_csv = tmp_path / "pred.csv"
    rc = predict.main([str(folder), "--model", str(model_path), "--out", str(out_csv),
                       "--sort", str(tmp_path / "sorted")])
    assert rc == 0
    with open(out_csv, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert set(rows[0]) == {"file", "pred_class", *[f"p_{c}" for c in CLASSES]}
    assert sum(1 for _ in (tmp_path / "sorted").rglob("*.*")) == 2
```

- [ ] **Step 2: 테스트가 실패하는지 확인**

Run: `.venv\Scripts\python -m pytest tests/test_predict.py -v`
Expected: FAIL — `ImportError: cannot import name 'predict' from 'src'`

- [ ] **Step 3: 구현**

`src/predict.py`:

```python
"""학습된 모델로 벌·유충 이미지를 분류한다.

실행: .venv\\Scripts\\python -m src.predict <파일|폴더> [--out 결과.csv] [--sort 정리할_폴더]
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError

from src.config import CLASSES, get_paths
from src.dataset import build_transforms
from src.train import load_trained_model

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def collect_images(inp: Path) -> list[Path]:
    if inp.is_file():
        return [inp]
    return sorted(p for p in inp.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


@torch.no_grad()
def predict_images(model, images: list[Path], input_size: int,
                   batch_size: int = 32) -> list[tuple[Path, int, list[float]]]:
    tf = build_transforms(False, input_size)
    results: list[tuple[Path, int, list[float]]] = []
    for start in range(0, len(images), batch_size):
        batch_paths, tensors = [], []
        for p in images[start:start + batch_size]:
            try:
                with Image.open(p) as im:
                    tensors.append(tf(im.convert("RGB")))
                batch_paths.append(p)
            except (UnidentifiedImageError, OSError) as e:
                print(f"[건너뜀] {p}: {e}", file=sys.stderr)
        if not tensors:
            continue
        probs = torch.softmax(model(torch.stack(tensors)), dim=1)
        for p, pr in zip(batch_paths, probs):
            results.append((p, int(pr.argmax()), [float(v) for v in pr]))
    return results


def write_predictions(results, out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "pred_class", *[f"p_{c}" for c in CLASSES]])
        for path, idx, probs in results:
            w.writerow([str(path), CLASSES[idx], *[f"{v:.4f}" for v in probs]])


def sort_into_folders(results, out_dir: Path) -> None:
    for path, idx, _ in results:
        target_dir = out_dir / CLASSES[idx]
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / path.name
        n = 1
        while target.exists():
            target = target_dir / f"{path.stem}_{n}{path.suffix}"
            n += 1
        shutil.copy2(path, target)


def main(argv: list[str] | None = None) -> int:
    paths = get_paths()
    ap = argparse.ArgumentParser(description="벌·유충 이미지 질병 분류")
    ap.add_argument("input", type=Path, help="이미지 파일 또는 폴더")
    ap.add_argument("--model", type=Path, default=paths.models / "best.pt")
    ap.add_argument("--out", type=Path, default=paths.reports / "predictions.csv")
    ap.add_argument("--sort", type=Path, default=None, help="예측 클래스별 폴더로 복사할 위치")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args(argv)

    if not args.model.exists():
        print(f"[오류] 모델 {args.model} 이(가) 없습니다.", file=sys.stderr)
        return 1
    if not args.input.exists():
        print(f"[오류] {args.input} 이(가) 없습니다.", file=sys.stderr)
        return 1
    images = collect_images(args.input)
    if not images:
        print("[오류] 이미지가 없습니다.", file=sys.stderr)
        return 1

    model, input_size = load_trained_model(args.model)
    results = predict_images(model, images, input_size, args.batch_size)
    write_predictions(results, args.out)
    if args.sort is not None:
        sort_into_folders(results, args.sort)
    print(f"[완료] {len(results)}장 분류 → {args.out}" + (f", 정리: {args.sort}" if args.sort else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `.venv\Scripts\python -m pytest tests/test_predict.py -v`
Expected: 4 passed

- [ ] **Step 5: 전체 테스트**

Run: `.venv\Scripts\python -m pytest -v`
Expected: 48 passed

---

### Task 9: 실제 데이터로 실행

이 작업은 사용자 준비(AI Hub 승인, API 키)가 끝난 뒤에 한다. 오래 걸리는 단계(다운로드, 잘라내기, 학습)는 백그라운드로 돌리고 끝나면 결과를 확인한다.

- [ ] **Step 1: 사용자 준비 확인**

사용자가 할 일:
1. AI Hub 가입 → 데이터셋 71667 다운로드 신청 → 승인.
2. AI Hub 마이페이지에서 API 키 발급.
3. PowerShell에서 `[Environment]::SetEnvironmentVariable("AIHUB_API_KEY", "<키>", "User")` 실행 후 터미널(또는 앱)을 다시 연다.
4. OneDrive 동기화 일시 중지(작업 표시줄 OneDrive 아이콘 → 설정 → 동기화 일시 중지, 최대 24시간).

확인: `.venv\Scripts\python -c "import os; print('키 있음' if os.environ.get('AIHUB_API_KEY') else '키 없음')"` → `키 있음`

- [ ] **Step 2: 다운로드 (백그라운드)**

Run: `.venv\Scripts\python -m src.download`
Expected: `[완료] ...\data\raw\VL.zip`, `[완료] ...\data\raw\VS.zip`. 실패하면 오류 메시지(HTTP 상태, 디스크)를 사용자에게 그대로 보여 준다. HTTP 응답이 tar가 아니라서 실패하면(예: `tarfile.ReadError`) 응답 앞부분을 확인하고 `download.py`의 해제 방식을 고친 뒤 다시 받는다.

- [ ] **Step 3: 실제 라벨 구조 확인**

Run:

```powershell
.venv\Scripts\python -c "import zipfile,json; z=zipfile.ZipFile('data/raw/VL.zip'); n=[x for x in z.namelist() if x.endswith('.json')]; print(len(n)); d=json.loads(z.read(n[0]).decode('utf-8-sig')); print(d['categories']); print(d['image']); print(d['annotations'][:2]); print(d['colony'])"
```

Expected: JSON 약 31,200개, `categories`에 7개 클래스 이름, bbox가 `[x1, y1, x2, y2]`이고 x2>x1, y2>y1. 다르면 `parse_label`을 고치고 Task 3 테스트를 다시 돌린다.

- [ ] **Step 4: 연기 테스트 (별도 데이터 루트)**

```powershell
$env:BEE_DATA_DIR = "$PWD\data_smoke"
.venv\Scripts\python -m src.crop --label-zip data\raw\VL.zip --image-zip data\raw\VS.zip --limit 60
.venv\Scripts\python -m src.split
.venv\Scripts\python -m src.train --epochs-head 1 --epochs-finetune 1 --limit 200 --workers 0
Remove-Item Env:BEE_DATA_DIR
Remove-Item -Recurse -Force data_smoke
```

Expected: 각 단계가 오류 없이 끝나고 crop이 수백 개 생긴다. 점수는 의미 없다. 실제 분할 결과와 섞이지 않도록 반드시 `data_smoke`에서 돌린다. `evaluate.py`는 연기 테스트에서도 실행하지 않는다(CLAUDE.md: test는 최종 판정 때만).

- [ ] **Step 5: 전체 잘라내기 (백그라운드, 1~2시간 예상)**

Run: `.venv\Scripts\python -m src.crop`
Expected: `[완료] 사진 약 31,200장 처리, crop ...개 저장`. `data/reports/crop_skipped.csv`의 reason별 개수를 세어서, no_image/bad_image가 전체의 1%를 넘으면 사용자에게 알린다.

- [ ] **Step 6: 분할**

Run: `.venv\Scripts\python -m src.split`
Expected: `data/splits/train.csv`, `val.csv`, `test.csv`, `unused.csv`와 `data/reports/split_summary.txt`(분할 방식, 세트×클래스 개수표)가 생긴다. 개수표로 모든 클래스가 세트마다 있는지 확인한다. test.csv 내용은 열어 보지 않는다.

- [ ] **Step 7: 원본 zip 삭제 여부를 사용자에게 묻기**

crop 개수와 분할 결과를 보여 주고 `data/raw/VS.zip`(25.7GB) 삭제 여부를 묻는다. 사용자가 동의할 때만 지운다. 그 뒤 OneDrive 동기화를 다시 켜도 된다고 안내한다.

- [ ] **Step 8: 학습 (백그라운드, 수 시간 예상)**

Run: `.venv\Scripts\python -m src.train`
중간에 멈추면: `.venv\Scripts\python -m src.train --resume`
Expected: `data/models/best.pt`, `data/reports/train_log.csv`, `data/scoreboard.csv`에 stage=val 한 줄. 로그에서 val 질병 재현율 평균이 오르는지 확인하고 사용자에게 보고한다.

- [ ] **Step 9: 최종 판정 (사용자가 "최종 판정"이라고 말한 뒤에만, 한 번)**

Run: `.venv\Scripts\python -m src.evaluate`
Expected: 질병 재현율 평균, 정확도, macro F1, 클래스별 지표, `data/reports/confusion_matrix.png`, `scoreboard.csv`에 stage=test 한 줄. 사용자에게 보고하고, 응애 재현율이 낮으면 입력 크기를 키워 재학습하는 것을 다음 단계로 제안한다.
