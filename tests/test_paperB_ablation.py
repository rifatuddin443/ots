"""The expert-group helper of the Paper B real-link ablation (experiments/paperB_real_ablation)."""

import pytest

from experiments import paperB_real_ablation as A
from fhew.config import prediction_expert_specs


@pytest.mark.parametrize("M", [3, 16, 23, 32, 37, 47, 64])
def test_every_default_expert_has_a_group(M):
    for s in prediction_expert_specs(M):
        assert A.group_of(s.label) in (*A.GROUPS, "floor")


def test_groups_are_disjoint():
    labels = [lab for v in A.GROUPS.values() for lab in v] + list(A.FLOOR)
    assert len(labels) == len(set(labels))


def test_unknown_label_raises():
    with pytest.raises(KeyError):
        A.group_of("no_such_expert")


@pytest.mark.parametrize("M", [16, 23])
def test_full_arm_is_the_default_predictor(M):
    full = [s.label for s in A.arm_specs(M, "full")]
    assert full == [s.label for s in A.base_specs(M)]
    if M == 23:                                  # register experts need a power of two
        assert "lfsr" not in full and "bm_wide" not in full
    else:
        assert "lfsr" in full and "bm_wide" in full


@pytest.mark.parametrize("M", [16, 47])
def test_minus_and_only_partition(M):
    full = {s.label for s in A.arm_specs(M, "full")}
    for g in A.GROUPS:
        minus = {s.label for s in A.arm_specs(M, f"minus_{g}")}
        present = full & set(A.GROUPS[g])
        assert minus == full - present
        assert "barrage" in minus
    only = {s.label for s in A.arm_specs(M, "only_sweep_cycle")}
    assert only == {"sweep", "cycle", "barrage"}
    assert {s.label for s in A.arm_specs(M, "only_universal")} == {
        "context_mixing", "phase_space", "barrage"}
    assert {s.label for s in A.arm_specs(M, "only_rule_search")} == {"rule_search", "barrage"}


def test_sensor_unaware_arm():
    from fhew.sensor import SensorModel
    s = A._sensor("sensor_unaware", SensorModel(0.8, 0.02))
    assert (s.p_d, s.p_fa) == (1.0, 0.0)
    d = SensorModel(0.8, 0.02)
    assert A._sensor("full", d) is d
    assert [x.label for x in A.arm_specs(16, "sensor_unaware")] == [
        x.label for x in A.arm_specs(16, "full")]


def test_groups_present_reports_only_built_experts():
    g = A.groups_present(23)
    assert "lfsr" not in g["identification"]
    assert g["floor"] == ["barrage"]
