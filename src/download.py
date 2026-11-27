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


def merge_parts(directory: Path, only: str | None = None) -> list[Path]:
    """남아 있는 <이름>.partN 파일을 번호 순서로 <이름> 뒤에 이어 붙이고 지운다.

    only 를 주면 그 이름의 part만 합친다. 번호가 빠진 part가 있으면 DownloadError.
    """
    groups: dict[str, list[tuple[int, Path]]] = {}
    for p in directory.iterdir():
        m = _PART_RE.match(p.name)
        if m and p.is_file() and (only is None or m["prefix"] == only):
            groups.setdefault(m["prefix"], []).append((int(m["num"]), p))
    merged: list[Path] = []
    for prefix, parts in sorted(groups.items()):
        parts.sort()
        nums = [n for n, _ in parts]
        target = directory / prefix
        if not target.exists():
            # 파일이 아직 없으면 part0부터 빠짐없이 있어야 한다(0, 1, 2 ...).
            if nums != list(range(len(nums))):
                raise DownloadError(
                    f"{prefix}의 part 조각이 빠졌습니다: 있는 번호 {nums}. 지우고 다시 받으세요."
                )
            parts[0][1].replace(target)  # 첫 part는 이름만 바꿔서 복사 없이 시작
            parts = parts[1:]
        elif nums != list(range(nums[0], nums[0] + len(nums))):
            # 이미 앞부분이 쓰여 있으면 남은 조각은 번호가 끊기지 않고 이어져야 한다.
            raise DownloadError(
                f"{prefix}의 part 조각 번호가 중간에 끊겼습니다: 있는 번호 {nums}. 지우고 다시 받으세요."
            )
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
    # 이전에 중간에 멈춘 찌꺼기가 있으면 먼저 지운다(없으면 아무 일도 없다).
    _cleanup_partial(dest, name)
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
        except BaseException:
            # Ctrl+C 같은 중단도 포함해서, 실패하면 반쪽짜리 파일을 남기지 않는다.
            _cleanup_partial(dest, name)
            raise
    merge_parts(dest, only=name)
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
