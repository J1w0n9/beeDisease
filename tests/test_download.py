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


def test_stale_leftover_parts_do_not_corrupt_redownload(tmp_path):
    # 이전 실행이 중간에 멈춰서 남은 찌꺼기 조각이 있어도 결과는 깨지지 않아야 한다.
    data = _zip_bytes()
    (tmp_path / "VS.zip.part0").write_bytes(b"stale0")
    (tmp_path / "VS.zip.part1").write_bytes(b"stale1")
    tar = _tar_bytes([(f"{PREFIX}VS.zip.part{i}", c) for i, c in enumerate(_split3(data))])
    out = download_file("VS.zip", 521779, tmp_path, "k", session=FakeSession(FakeResponse(200, tar)))
    assert out.read_bytes() == data
    assert not list(tmp_path.glob("*.part*"))


def test_merge_raises_when_part0_is_missing(tmp_path):
    # part0 없이 part1, part2만 있으면 파일을 만들면 안 된다.
    (tmp_path / "VS.zip.part1").write_bytes(b"b")
    (tmp_path / "VS.zip.part2").write_bytes(b"c")
    with pytest.raises(DownloadError, match="빠졌습니다"):
        merge_parts(tmp_path)
    assert not (tmp_path / "VS.zip").exists()


def test_merge_only_touches_the_named_file(tmp_path):
    # VS.zip만 합치라고 했으면 VL.zip의 조각은 그대로 남아 있어야 한다.
    (tmp_path / "VS.zip.part0").write_bytes(b"a")
    (tmp_path / "VL.zip.part0").write_bytes(b"b")
    (tmp_path / "VL.zip.part1").write_bytes(b"c")
    merge_parts(tmp_path, only="VS.zip")
    assert (tmp_path / "VS.zip").read_bytes() == b"a"
    assert (tmp_path / "VL.zip.part0").exists()
    assert (tmp_path / "VL.zip.part1").exists()
    assert not (tmp_path / "VL.zip").exists()
