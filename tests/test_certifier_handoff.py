"""Tests for the top-K homotopy-diverse certifier handoff contract."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from dhb_xr.optimization import (
    ArmProxyModel,
    CertifierHandoff,
    CertifierVerdict,
    HandoffContractError,
    HandPathCandidate,
    SphereESDF,
    WholeBodyCertifier,
    propose_detour_candidates,
    score_hand_path,
    select_homotopy_diverse_top_k,
)
from dhb_xr.optimization.certifier_handoff import HANDOFF_SCHEMA_VERSION, arc_length_progress


def _line(n: int = 20, offset: float = 0.0) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n)
    return np.stack([s, offset * np.sin(np.pi * s), 0 * s], axis=1)


def _cand(cid: str, cls: str, score: float, **kw) -> HandPathCandidate:
    return HandPathCandidate(
        candidate_id=cid, positions=_line(), homotopy_class=cls, score=score, **kw
    )


def test_candidate_defaults_and_progress():
    c = _cand("a", "over", 1.0)
    assert c.progress[0] == 0.0 and c.progress[-1] == 1.0
    assert np.all(np.diff(c.progress) >= 0)
    assert np.allclose(c.progress, np.linspace(0, 1, 20))
    assert c.arm_min_clearance_m is None
    with pytest.raises(ValueError):
        c.positions[0, 0] = 1.0  # read-only
    assert np.allclose(arc_length_progress(np.zeros((3, 3))), [0.0, 0.5, 1.0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"candidate_id": ""},
        {"homotopy_class": ""},
        {"positions": np.zeros((1, 3))},
        {"positions": np.zeros((5, 2))},
        {"positions": np.full((5, 3), np.nan)},
        {"quaternions_wxyz": np.zeros((20, 4))},
        {"quaternions_wxyz": np.tile([1.0, 0, 0, 0], (19, 1))},
        {"progress": np.linspace(1, 0, 20)},
        {"linear_invariants": np.zeros((20, 4))},
        {"arm_proxy": {"min_clearance_m": 0.1}},
        {"score": float("nan")},
        {"endpoint_error_m": -1.0},
    ],
)
def test_candidate_validation(kwargs):
    base = dict(candidate_id="a", positions=_line(), homotopy_class="over")
    base.update(kwargs)
    with pytest.raises(HandoffContractError):
        HandPathCandidate(**base)


def test_candidate_round_trip_with_infinite_clearance():
    c = HandPathCandidate(
        candidate_id="x",
        positions=_line(),
        homotopy_class="left|over",
        homotopy_signature=("left", "over"),
        quaternions_wxyz=np.tile([1.0, 0, 0, 0], (20, 1)),
        linear_invariants=np.ones((19, 4)),
        tangent_error_rad=0.0,
        arm_proxy={"min_clearance_m": 0.03, "reach_ok": True, "swivel_rad": [0.0] * 20},
        metadata={"amp": np.float64(0.1), "ids": np.arange(3)},
    )
    d = json.loads(json.dumps(c.to_dict()))
    assert d["min_hand_clearance_m"] == "inf"
    c2 = HandPathCandidate.from_dict(d)
    assert math.isinf(c2.min_hand_clearance_m)
    assert c2.to_dict() == c.to_dict()
    assert np.array_equal(c2.positions, c.positions)
    assert c2.homotopy_signature == ("left", "over")
    with pytest.raises(HandoffContractError):
        HandPathCandidate.from_dict({"positions": _line().tolist()})


def test_verdict_contract():
    ok = CertifierVerdict("a", True, joint_trajectory=np.zeros((20, 7)))
    bad = CertifierVerdict(
        "b", False, first_violation={"phase": 0.4, "link": "elbow", "kind": "collision"}
    )
    for v in (ok, bad):
        assert (
            CertifierVerdict.from_dict(json.loads(json.dumps(v.to_dict()))).to_dict() == v.to_dict()
        )
    with pytest.raises(HandoffContractError):
        CertifierVerdict("a", False, first_violation={"phase": 0.4, "kind": "friction"})
    with pytest.raises(HandoffContractError):
        CertifierVerdict("a", False, first_violation={"phase": 1.4, "kind": "limit"})
    with pytest.raises(HandoffContractError):
        CertifierVerdict("a", True, first_violation={"phase": 0.1, "kind": "limit"})
    with pytest.raises(HandoffContractError):
        CertifierVerdict("a", True, joint_trajectory=np.zeros(7))
    with pytest.raises(HandoffContractError):
        CertifierVerdict.from_dict({"certified": True})


def test_handoff_contract_and_verdict_matching():
    cands = (_cand("a", "over", 0.1), _cand("b", "left", 0.2), _cand("c", "over", 0.3))
    h = CertifierHandoff(cands, k=4, safety_margin_m=0.02, metadata={"scene": "s1"})
    assert h.schema_version == HANDOFF_SCHEMA_VERSION
    assert h.homotopy_classes == ("over", "left")
    h2 = CertifierHandoff.from_json(h.to_json())
    assert h2.to_dict() == h.to_dict()
    verdicts = [
        CertifierVerdict("c", True),
        CertifierVerdict(
            "a", False, first_violation={"phase": 0.5, "link": "l", "kind": "balance"}
        ),
        CertifierVerdict("b", True),
    ]
    pairs = h.match_verdicts(verdicts)
    assert [c.candidate_id for c, _ in pairs] == ["a", "b", "c"]
    best = h.first_certified(verdicts)
    assert best is not None and best[0].candidate_id == "b"
    with pytest.raises(HandoffContractError, match="missing"):
        h.match_verdicts(verdicts[:2])
    with pytest.raises(HandoffContractError, match="unknown"):
        h.match_verdicts(verdicts + [CertifierVerdict("z", True)])
    with pytest.raises(HandoffContractError, match="duplicate"):
        h.match_verdicts(verdicts + [CertifierVerdict("a", True)])
    with pytest.raises(HandoffContractError):
        CertifierHandoff((cands[0], cands[0]), k=4)
    with pytest.raises(HandoffContractError):
        CertifierHandoff(cands, k=2)
    with pytest.raises(HandoffContractError):
        CertifierHandoff(cands, k=0)
    with pytest.raises(HandoffContractError):
        CertifierHandoff(cands, k=4, schema_version="other/9")
    other = HandPathCandidate("d", _line(), "over", frame_id="torso")
    with pytest.raises(HandoffContractError):
        CertifierHandoff(cands + (other,), k=4)


def test_select_best_per_class_then_fill_by_score():
    cands = [
        _cand("o1", "over", 0.10),
        _cand("o2", "over", 0.15),
        _cand("o3", "over", 0.20),
        _cand("l1", "left", 0.50),
        _cand("r1", "right", 0.90),
        _cand("u1", "under", math.inf),
    ]
    top = select_homotopy_diverse_top_k(cands, 4)
    assert [c.candidate_id for c in top] == ["o1", "l1", "r1", "u1"]
    top = select_homotopy_diverse_top_k(cands, 5)
    assert [c.candidate_id for c in top] == ["o1", "l1", "r1", "u1", "o2"]
    top2 = select_homotopy_diverse_top_k(cands, 2)
    assert [c.candidate_id for c in top2] == ["o1", "l1"]
    rng = np.random.default_rng(0)
    for _ in range(10):
        shuffled = [cands[i] for i in rng.permutation(len(cands))]
        assert select_homotopy_diverse_top_k(shuffled, 5) == select_homotopy_diverse_top_k(cands, 5)
    tie = [_cand("b", "x", 1.0), _cand("a", "x", 1.0)]
    assert select_homotopy_diverse_top_k(tie, 1)[0].candidate_id == "a"
    with pytest.raises(ValueError):
        select_homotopy_diverse_top_k(cands, 0)
    with pytest.raises(HandoffContractError):
        select_homotopy_diverse_top_k(cands + [cands[0]], 3)


def test_select_filters():
    arm_ok = {"min_clearance_m": 0.01, "reach_ok": True}
    arm_bad = {"min_clearance_m": -0.01, "reach_ok": True}
    arm_far = {"min_clearance_m": 0.05, "reach_ok": False}
    cands = [
        _cand("a", "over", 0.1, min_hand_clearance_m=0.001, arm_proxy=arm_ok),
        _cand("b", "left", 0.2, min_hand_clearance_m=0.03, arm_proxy=arm_bad),
        _cand("c", "right", 0.3, min_hand_clearance_m=0.03, arm_proxy=arm_ok),
        _cand("d", "under", 0.4, min_hand_clearance_m=0.03, arm_proxy=arm_far),
        _cand("e", "over", 0.5, min_hand_clearance_m=0.03),
    ]
    ids = lambda xs: [c.candidate_id for c in xs]  # noqa: E731
    assert ids(select_homotopy_diverse_top_k(cands, 8, min_hand_clearance_m=0.02)) == [
        "b",
        "c",
        "d",
        "e",
    ]
    assert ids(select_homotopy_diverse_top_k(cands, 8, min_arm_clearance_m=0.0)) == ["a", "c", "d"]
    assert ids(select_homotopy_diverse_top_k(cands, 8, require_reach=True)) == ["a", "b", "c"]


def test_score_hand_path_terms():
    clear = SphereESDF(np.array([[5.0, 5.0, 5.0, 0.1]]))
    p = _line(40)
    sc = score_hand_path(p, clear, safety_margin_m=0.02)
    assert sc.score == 0.0 and sc.length_ratio == 1.0 and sc.arm is None
    blocked = SphereESDF(np.array([[0.5, 0.0, 0.0, 0.05]]))
    sb = score_hand_path(p, blocked, safety_margin_m=0.02)
    assert sb.hand_clearance_m < 0 and sb.score > 100.0
    longer = score_hand_path(_line(40, 0.1), clear, reference_length_m=1.0)
    assert longer.score == pytest.approx(longer.length_ratio - 1.0) and longer.score > 0
    far_arm = ArmProxyModel(shoulder=np.array([0.0, 2.0, 0.0]))
    assert math.isinf(score_hand_path(p, clear, arm_model=far_arm).score)
    near_arm = ArmProxyModel(shoulder=np.array([0.5, -0.4, 0.2]))
    sa = score_hand_path(0.4 * p + np.array([0.3, 0.0, 0.0]), clear, arm_model=near_arm)
    assert sa.arm is not None and sa.arm.reach_ok and sa.arm_clearance_m > 0


class _MockCertifier:
    def certify(self, handoff):
        out = []
        for c in handoff.candidates:
            ok = (
                c.min_hand_clearance_m >= handoff.safety_margin_m
                and "under" not in c.homotopy_class
            )
            fv = None if ok else {"phase": 0.5, "link": "forearm", "kind": "collision"}
            out.append(CertifierVerdict(c.candidate_id, ok, first_violation=fv))
        return out


def test_end_to_end_multi_obstacle_handoff():
    s = np.linspace(0.0, 1.0, 80)
    path = np.stack([0.6 * s, 0.05 * np.sin(np.pi * s), 0.02 * np.sin(2 * np.pi * s)], axis=1)
    esdf = SphereESDF(np.array([[*path[22], 0.025], [*path[58], 0.025]]))
    cands = propose_detour_candidates(
        path, esdf, arm_model=ArmProxyModel(shoulder=np.array([0.3, -0.35, 0.1]))
    )
    feasible = [c for c in cands if c.min_hand_clearance_m >= 0.02]
    top = select_homotopy_diverse_top_k(cands, 8, min_hand_clearance_m=0.02)
    assert len(top) == 8
    assert len({c.homotopy_class for c in top}) == min(8, len({c.homotopy_class for c in feasible}))
    assert all(len(c.homotopy_signature) == 2 for c in top)
    handoff = CertifierHandoff(tuple(top), k=8, safety_margin_m=0.02)
    restored = CertifierHandoff.from_json(handoff.to_json())
    assert restored.to_dict() == handoff.to_dict()
    certifier = _MockCertifier()
    assert isinstance(certifier, WholeBodyCertifier)
    verdicts = certifier.certify(restored)
    chosen = handoff.first_certified(verdicts)
    assert chosen is not None and "under" not in chosen[0].homotopy_class
