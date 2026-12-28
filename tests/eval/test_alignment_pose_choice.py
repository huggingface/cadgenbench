"""Which pose :func:`align_cached_mesh` picks when several fit almost equally well."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cadgenbench.common.mesh import Mesh, deflection_for_bbox, tessellate_and_validate
from cadgenbench.eval.alignment import align_cached_mesh


class _Part:
    """The one thing the aligner reads from its inputs: a trusted mesh."""

    def __init__(self, mesh: Mesh) -> None:
        self._mesh = mesh

    def mesh(self) -> Mesh:
        return self._mesh


def _mesh(part, tmp_path: Path) -> Mesh:  # type: ignore[no-untyped-def]
    from build123d import export_step

    path = tmp_path / "part.step"
    export_step(part, str(path))
    size = part.bounding_box().size
    diag = float(np.linalg.norm([size.X, size.Y, size.Z]))
    return tessellate_and_validate(path, deflection_for_bbox(diag))


def _moved(mesh: Mesh, R: np.ndarray, t: tuple[float, float, float]) -> Mesh:
    vertices = np.asarray(mesh.vertices, dtype=np.float64) @ R.T + np.asarray(t)
    return Mesh(vertices, mesh.triangles, mesh.linear_deflection_mm)


def _turn(axis: int, degrees: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(np.radians(degrees) * np.eye(3)[axis]).as_matrix()


def _angle(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


@pytest.fixture(scope="module")
def thin_plate(tmp_path_factory) -> Mesh:  # type: ignore[no-untyped-def]
    """A wide, thin plate with holes and a rib that leave it no symmetry."""
    from build123d import Box, Cylinder, Pos

    part = Box(200, 120, 6) + Pos(-60, 20, 4) * Box(50, 6, 6)
    for x, y, r in ((80, 45, 5), (-85, -40, 8), (30, -30, 12)):
        part -= Pos(x, y, 0) * Cylinder(r, 10)
    return _mesh(part, tmp_path_factory.mktemp("plate"))


@pytest.fixture(scope="module")
def round_flange(tmp_path_factory) -> Mesh:  # type: ignore[no-untyped-def]
    """Nearly round: two principal moments almost equal, four holes and a notch."""
    from build123d import Box, Cylinder, Pos

    part = Cylinder(100, 12)
    for x, y in ((60, 60), (-60, 60), (-60, -60), (60, -60)):
        part -= Pos(x, y, 0) * Cylinder(8, 20)
    part -= Pos(97, 0, 0) * Box(10, 8, 20)
    return _mesh(part, tmp_path_factory.mktemp("flange"))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_exact_pose_beats_a_tilted_one_that_rotates_less(thin_plate: Mesh, axis: int) -> None:
    E = _turn(axis, 180)
    fit = align_cached_mesh(_Part(thin_plate), _Part(_moved(thin_plate, E, (0, 0, 0))))
    assert _angle(fit.rotation @ E.T) < 0.05


def test_a_small_shift_is_not_left_in_place(thin_plate: Mesh) -> None:
    target = _moved(thin_plate, np.eye(3), (0, 0, 1.0))
    fit = align_cached_mesh(_Part(thin_plate), _Part(target))
    np.testing.assert_allclose(fit.mesh.vertices, target.vertices, atol=0.2)


@pytest.mark.parametrize("quarter", [90, 180, 270])
def test_a_nearly_round_part_finds_its_angle(round_flange: Mesh, quarter: int) -> None:
    E = _turn(2, quarter)
    fit = align_cached_mesh(_Part(round_flange), _Part(_moved(round_flange, E, (0, 0, 0))))
    assert _angle(fit.rotation @ E.T) < 0.1


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_a_symmetric_part_keeps_its_orientation(tmp_path: Path, seed: int) -> None:
    from build123d import Box

    square = _mesh(Box(40.0, 40.0, 1.2), tmp_path)
    fit = align_cached_mesh(
        _Part(_moved(square, np.eye(3), (4.0, -3.0, 2.0))), _Part(square), seed=seed,
    )
    assert _angle(fit.rotation) < 1.0
