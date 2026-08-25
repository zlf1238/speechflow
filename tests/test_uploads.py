"""uploads 落盘与清理测试"""
import time
from pathlib import Path

from asr import uploads


def test_save_upload_creates_file(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", str(tmp_path))
    path = uploads.save_upload(b"RIFF-test", "web", "test.wav")
    assert path is not None
    assert Path(path).exists()
    assert Path(path).read_bytes() == b"RIFF-test"
    # 路径含日期目录和 source 前缀
    assert "web_" in Path(path).name


def test_save_upload_sanitizes_filename(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", str(tmp_path))
    path = uploads.save_upload(b"data", "service", "../evil/..\\name.wav")
    assert path is not None
    # 不产生目录穿越
    assert "../" not in path and "..\\" not in path


def test_cleanup_removes_old_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "UPLOADS_DIR", str(tmp_path))
    import datetime as dt
    old = tmp_path / (dt.date.today() - dt.timedelta(days=31)).isoformat()
    old.mkdir(parents=True)
    (old / "x.wav").write_bytes(b"x")
    new = tmp_path / dt.date.today().isoformat()
    new.mkdir(parents=True)
    uploads._cleanup_uploads_once()
    assert not old.exists()
    assert new.exists()
