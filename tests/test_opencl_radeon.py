# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""CPU-only unit tests for device enumeration in opencl_radeon.py."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

import opencl_radeon as radeon


class _FakeLogicError(Exception):
    pass


@dataclass
class _FakeDevice:
    name: str
    max_compute_units: int
    max_work_group_size: int
    extensions: str
    _board_name_amd: str | None = None
    fail_board_query: bool = False
    forbid_board_query: bool = False

    @property
    def board_name_amd(self) -> str:
        if self.forbid_board_query:
            raise AssertionError("board_name_amd must not be read without cl_amd_device_attribute_query")
        if self.fail_board_query:
            raise _FakeLogicError("BOARD_NAME_AMD unsupported")
        assert self._board_name_amd is not None
        return self._board_name_amd


class _FakePlatform:
    def __init__(self, devices: list[_FakeDevice]) -> None:
        self._devices = devices

    def get_devices(self) -> list[_FakeDevice]:
        return list(self._devices)


def _fake_opencl(
    platforms: list[_FakePlatform] | None = None,
    *,
    platform_error: Exception | None = None,
) -> Any:
    def get_platforms() -> list[_FakePlatform]:
        if platform_error is not None:
            raise platform_error
        return list(platforms or [])

    return SimpleNamespace(LogicError=_FakeLogicError, get_platforms=get_platforms)


def _valid_radeon() -> _FakeDevice:
    return _FakeDevice(
        name=radeon.DEVICE_NAME,
        max_compute_units=radeon.COMPUTE_UNITS,
        max_work_group_size=radeon.LOCAL,
        extensions="cl_khr_fp64 cl_amd_device_attribute_query",
        _board_name_amd=radeon.BOARD,
    )


def test_board_name_requires_amd_extension_and_handles_logic_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(radeon, "cl", _fake_opencl())
    non_amd = _FakeDevice(
        name="Intel(R) UHD Graphics",
        max_compute_units=24,
        max_work_group_size=256,
        extensions="cl_khr_fp64",
        forbid_board_query=True,
    )
    broken = _FakeDevice(
        name=radeon.DEVICE_NAME,
        max_compute_units=radeon.COMPUTE_UNITS,
        max_work_group_size=radeon.LOCAL,
        extensions="cl_amd_device_attribute_query cl_khr_fp64",
        fail_board_query=True,
    )
    assert radeon.board_name(non_amd) == ""
    assert radeon.board_name(broken) == ""
    assert radeon.board_name(_valid_radeon()) == radeon.BOARD


def test_select_device_skips_non_amd_and_finds_radeon(monkeypatch: pytest.MonkeyPatch) -> None:
    non_amd = _FakeDevice(
        name="Portable Computing Language CPU",
        max_compute_units=16,
        max_work_group_size=4096,
        extensions="cl_khr_fp64",
        forbid_board_query=True,
    )
    dgpu = _valid_radeon()
    platform = _FakePlatform([non_amd, dgpu])
    assert dgpu.max_compute_units == radeon.COMPUTE_UNITS
    assert dgpu.max_work_group_size == radeon.LOCAL
    assert "cl_khr_fp64" in dgpu.extensions
    assert dgpu.board_name_amd == radeon.BOARD
    assert platform.get_devices() == [non_amd, dgpu]
    monkeypatch.setattr(radeon, "cl", _fake_opencl([platform]))
    chosen_platform, chosen_device = radeon.select_device()
    assert chosen_platform is platform
    assert chosen_device is dgpu


def test_select_device_rejects_missing_ambiguous_no_platform_and_invalid_caps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        radeon,
        "cl",
        _fake_opencl(platform_error=_FakeLogicError("clGetPlatformIDs failed: PLATFORM_NOT_FOUND_KHR")),
    )
    with pytest.raises(SystemExit, match="found 0"):
        radeon.select_device()

    monkeypatch.setattr(radeon, "cl", _fake_opencl([_FakePlatform([_valid_radeon(), _valid_radeon()])]))
    with pytest.raises(SystemExit, match="found 2"):
        radeon.select_device()

    no_fp64 = _FakeDevice(
        name=radeon.DEVICE_NAME,
        max_compute_units=radeon.COMPUTE_UNITS,
        max_work_group_size=radeon.LOCAL,
        extensions="cl_amd_device_attribute_query",
        _board_name_amd=radeon.BOARD,
    )
    monkeypatch.setattr(radeon, "cl", _fake_opencl([_FakePlatform([no_fp64])]))
    with pytest.raises(SystemExit, match="cl_khr_fp64"):
        radeon.select_device()
