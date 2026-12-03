"""The v2 ``pyramid_verify_levels`` control and the decoded-cache read path.

``pyramid_verify_levels`` maps to the engine's ``min_verify_level`` (Halcon's
second NumLevels value). It defaults to 0 so published requests keep verifying at
full resolution; setting it lets a single-pose search verify at the coarse level
and take the short-circuit. The decoded cache must read a published entry on one
descriptor so a concurrent LRU eviction cannot turn a hit into a corrupt count.
"""

from __future__ import annotations

import shutil
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from measure_api.v2.app import create_app
from measure_api.v2.families.templates import TemplateSearch, _engine_options
from measure_api.v2.files import SharedFiles
from measure_api.v2.models import ServiceSettings

DATA = Path(__file__).parent / "data" / "template-precision" / "tooth"


class TestVerifyLevelsContract:
    def test_default_is_zero(self):
        assert TemplateSearch().pyramid_verify_levels == 0

    def test_maps_to_engine_min_verify_level(self):
        options = TemplateSearch(pyramid_levels=1, pyramid_verify_levels=1,
                                 pyramid_max_template_size=1000)
        engine = _engine_options(options, algorithm="ncc", radius_px=24.0)
        assert engine.min_verify_level == 1
        assert engine.decimate_exponent == 1

    def test_out_of_range_rejected(self):
        with pytest.raises(Exception):
            TemplateSearch(pyramid_verify_levels=9)
        with pytest.raises(Exception):
            TemplateSearch(pyramid_verify_levels=-1)


@pytest.fixture
def client(tmp_path):
    shutil.copy(DATA / "frame-sc.png", tmp_path / "frame-sc.png")
    shutil.copy(DATA / "template.npz", tmp_path / "template.npz")
    settings = ServiceSettings(shared_roots={"exchange": tmp_path}, max_workers=1)
    with TestClient(create_app(settings)) as value:
        yield value


def _search(client, **override):
    search = {
        "score_threshold": 0.5, "max_matches": 1, "overlap": 0.3, "subpixel": True,
        "angle_min": 0, "angle_max": 0, "angle_step": 1,
        "scale_min": 1, "scale_max": 1, "scale_step": 0.1,
        "coarse_fine": False, "pyramid_levels": 1,
        "pyramid_max_template_size": 1000,
    }
    search.update(override)
    body = {"image": {"root": "exchange", "path": "frame-sc.png"},
            "template": {"root": "exchange", "path": "template.npz"},
            "search": search}
    return client.post("/api/v2/template-matches", json=body).json()["result"]


class TestVerifyLevelsService:
    def test_verify_level_reported(self, client):
        result = _search(client, pyramid_verify_levels=1)
        assert result["valid"], result
        assert result["diagnostics"]["verify_level"] == 1

    def test_default_verify_zero(self, client):
        result = _search(client)
        assert result["valid"], result
        assert result["diagnostics"]["verify_level"] == 0

    def test_single_pose_short_circuit(self, client):
        result = _search(client, pyramid_verify_levels=1)
        assert result["valid"], result
        assert result["diagnostics"]["search_plan"]["search_strategy"] == "single_decimated"


class TestDecodedCacheRead:
    def _publish(self, directory: Path, key: str, image: np.ndarray) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (key + ".cache")
        import io
        buf = io.BytesIO()
        np.save(buf, image, allow_pickle=False)
        payload = buf.getvalue()
        checksum = zlib.crc32(payload) & 0xFFFFFFFF
        path.write_bytes(payload + struct.pack("<II", checksum, len(payload)))
        return path

    def test_reads_valid_entry(self, tmp_path):
        image = np.arange(60, dtype=np.uint8).reshape(6, 10)
        path = self._publish(tmp_path, "k", image)
        got = SharedFiles._read_cached(path)
        np.testing.assert_array_equal(got, image)

    def test_missing_entry_is_clean_miss(self, tmp_path):
        # A vanished (evicted) entry is a miss, not a corrupt payload.
        assert SharedFiles._read_cached(tmp_path / "absent.cache") is None

    def test_truncated_entry_is_corrupt(self, tmp_path):
        path = tmp_path / "bad.cache"
        path.write_bytes(b"\x93NUMPY" + b"\x00" * 4)
        assert SharedFiles._read_cached(path) is None

    def test_read_survives_unlink_after_open(self, tmp_path, monkeypatch):
        # Once the descriptor is open, unlinking the path (LRU eviction) must not
        # abort the read: POSIX keeps the inode alive through the open fd.
        image = np.arange(60, dtype=np.uint8).reshape(6, 10)
        path = self._publish(tmp_path, "k", image)
        real_open = Path.open

        def open_then_unlink(self, *a, **kw):
            handle = real_open(self, *a, **kw)
            if self == path:
                path.unlink()
            return handle

        monkeypatch.setattr(Path, "open", open_then_unlink)
        got = SharedFiles._read_cached(path)
        np.testing.assert_array_equal(got, image)
