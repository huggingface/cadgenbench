# Copyright 2026 Hugging Face
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Editing-task no-op baseline + shape-axis renormalization.

For an editing fixture the unedited ``input.step`` is a valid,
near-GT solid, so the global shape-similarity metric scores it high.
The "no-op" strategy (return the input unchanged) can therefore beat a
real edit attempt that perturbs the unchanged bulk. To stop rewarding
that, the **shape-similarity axis is renormalized against the no-op
baseline**::

    b_shape   = shape_similarity(input.step, GT)        # the no-op's score
    s_renorm  = max(0, (s_raw - b_shape) / (1 - b_shape))

The no-op maps to ``0``, a perfect candidate stays at ``1``, and
anything at or below the no-op floors at ``0``. Topology and interface
match stay **raw** (most edits leave them unchanged, and where they do
not they already discriminate). For editing fixtures the per-fixture
``cad_score`` reweights the three axes :data:`EDITING_AXIS_WEIGHTS`
(shape ``0.6``, interface ``0.3``, topology ``0.1``); generation uses
``GENERATION_AXIS_WEIGHTS`` (shape ``0.4``, interface ``0.4``, topology
``0.2``). The validity gate still hard-zeros.

``b_shape`` depends only on ``input.step`` + ``ground_truth.step`` +
the shape / alignment implementation, so it is a **fixture constant**.
It is precomputed once at authoring time (``sanity_check_gt.py
--write-baselines``) and committed to the GT dataset as
``<fixture>/edit_baseline.json``. The grader reads it back at eval
time (the GT-side files are exactly what HF Jobs downloads); it never
recomputes it per submission. The **presence** of ``edit_baseline.json``
in a fixture's GT dir is also the single source of truth that tells the
grader "this is an editing fixture, renormalize + reweight" — the
scorer never has to read the inputs-side ``description.yaml``.

Staleness: the baseline is stamped with ``cadgenbench_version``. If the
shape-similarity or alignment math changes (bump ``cadgenbench``'s
version), the committed baseline must be regenerated; the grader
hard-errors on a version mismatch rather than scoring against a stale
number.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from cadgenbench import __version__
from cadgenbench.common.artifacts import StepArtifacts
from cadgenbench.eval.shape_similarity import ComparisonResult, compare_step_files

logger = logging.getLogger(__name__)

# Committed per-fixture GT file holding the no-op baseline. Its presence
# is also the editing-fixture flag the grader keys off.
EDIT_BASELINE_NAME = "edit_baseline.json"

# Per-axis weights applied to ``cad_score`` for editing fixtures. Shape
# is the axis that actually resolves most edits, so it dominates; topology
# and interface are frequently non-discriminating on a given edit (the edit
# rarely changes Betti numbers or mating-interface fit) and are therefore
# nearly "free" for the no-op (submit the input unchanged), which only the
# shape axis is renormalized against. They are kept deliberately small so
# the no-op caps low: with shape renormalized to 0, the no-op score is at
# most ``interface + topology = 0.4``. See ``GENERATION_AXIS_WEIGHTS`` for
# the generation-task counterpart.
EDITING_AXIS_WEIGHTS: dict[str, float] = {
    "shape": 0.6,
    "interface": 0.3,
    "topology": 0.1,
}

# Require a measurable improvement over the no-op, not just distance
# from a theoretical perfect score. F1 sampling noise is about 2e-4.
EDIT_HEADROOM_FLOOR = 2e-3


def _score_submission(
    candidate: StepArtifacts, gt: StepArtifacts,
) -> tuple[float, ComparisonResult]:
    # A submitted STEP has no author-supplied mesh. Tessellate it at the
    # reference scale and align that mesh once, as evaluate_result does.
    comparison = compare_step_files(
        candidate.step_path, gt.step_path, candidate_artifacts=candidate, gt_artifacts=gt,
        align_in_memory=True,
    )
    score = comparison.scores.get("shape_similarity_score")
    if score is None or comparison.metric_errors:
        raise RuntimeError(
            f"Could not score {candidate.step_path} as a submission: {comparison.metric_errors}",
        )
    return float(score), comparison


def compute_edit_baseline(input_step: str | Path, gt_step: str | Path) -> dict:
    """Score the unchanged input and the target STEP as submissions.

    Only the reference uses its trusted sidecar. The theoretical headroom
    still defines the normalization denominator; the second score checks
    whether a submission can actually improve on the no-op.
    """
    gt = StepArtifacts(gt_step, is_ground_truth=True)
    scale = gt.deflection()
    source = StepArtifacts(input_step, deflection_override=scale, use_sidecar=False)
    target = StepArtifacts(gt_step, deflection_override=scale, use_sidecar=False)
    b_shape, comparison = _score_submission(source, gt)
    # Independent ICP runs can pick different poses for a symmetric part.
    # Never credit alignment noise as an edit of an identical mesh.
    a, b = source.mesh(), target.mesh()
    if np.array_equal(a.vertices, b.vertices) and np.array_equal(a.triangles, b.triangles):
        gt_score = b_shape
    else:
        gt_score, _ = _score_submission(target, gt)
    scores = comparison.scores
    ar_rmse = comparison.alignment_rmse
    return {
        "shape_similarity_score": b_shape,
        "shape_surface_distance_f1": scores.get("shape_surface_distance_f1"),
        "shape_volume_iou": scores.get("shape_volume_iou"),
        "alignment_rmse": round(float(ar_rmse), 4) if ar_rmse is not None else None,
        "headroom": round(1.0 - b_shape, 6),
        "gt_as_candidate_score": gt_score,
        "cadgenbench_version": __version__,
    }


def write_edit_baseline(gt_dir: str | Path, baseline: dict) -> Path:
    """Write a baseline only if the submitted target clears the no-op."""
    if "gt_as_candidate_score" not in baseline:
        raise ValueError(f"{gt_dir}: recompute the baseline with the target STEP as a submission")
    gain = baseline["gt_as_candidate_score"] - baseline["shape_similarity_score"]
    if not EDIT_HEADROOM_FLOOR <= gain <= 1.0:
        raise ValueError(
            f"{gt_dir}: invalid edit headroom ({gain:.6f}, minimum {EDIT_HEADROOM_FLOOR}); "
            "the target STEP does not improve enough on the unchanged input",
        )
    gt_dir = Path(gt_dir)
    out = gt_dir / EDIT_BASELINE_NAME
    out.write_text(json.dumps(baseline, indent=2) + "\n")
    return out


def read_edit_baseline(gt_dir: str | Path) -> dict | None:
    """Return the committed no-op baseline for a fixture, or ``None``.

    ``None`` means the fixture has no ``edit_baseline.json`` — i.e. it is
    not an editing fixture and is scored with the generation rules.
    """
    path = Path(gt_dir) / EDIT_BASELINE_NAME
    if not path.exists():
        return None
    return json.loads(path.read_text())


def check_baseline_fresh(baseline: dict, fixture_name: str) -> None:
    """Raise if the committed baseline was produced by a different cadgenbench.

    Called on the grader's hot path for editing fixtures. A version
    mismatch means the shape / alignment math may have moved under the
    cached ``b_shape``; rather than silently score against a stale
    number we fail loud and point the operator at the regeneration step.
    """
    base_ver = baseline.get("cadgenbench_version")
    if base_ver != __version__:
        raise RuntimeError(
            f"{EDIT_BASELINE_NAME} for fixture {fixture_name!r} was computed "
            f"with cadgenbench {base_ver!r} but the grader is running "
            f"{__version__!r}. The no-op baseline is stale; regenerate it "
            f"with `sanity_check_gt.py --all --write-baselines` and re-commit "
            f"the GT dataset.",
        )


def renormalize_shape(raw_shape: float, b_shape: float) -> float:
    """Map the raw shape-similarity score onto the no-op-anchored ``[0, 1]`` scale.

    ``b_shape`` (the no-op) maps to ``0``; a perfect candidate maps to
    ``1``; anything at or below the no-op floors at ``0``. The degenerate
    zero-headroom case (``b_shape >= 1``) should never reach scoring
    because the authoring gate (:data:`EDIT_HEADROOM_FLOOR`) rejects such
    fixtures, but it is handled defensively.
    """
    headroom = 1.0 - b_shape
    if headroom <= 0.0:
        return 1.0 if raw_shape > b_shape else 0.0
    return max(0.0, min(1.0, (raw_shape - b_shape) / headroom))
