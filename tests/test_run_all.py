"""The default sweep in scripts/run_all.py: every registered experiment must be runnable by it."""

import inspect

import pytest

from scripts import run_all


@pytest.mark.parametrize("name", sorted(run_all.EXPERIMENTS))
def test_registered_experiment_has_the_interface_run_all_calls(name):
    mod = run_all.EXPERIMENTS[name]
    assert isinstance(mod.NAME, str)
    assert callable(getattr(mod, "plot", None)), f"{name} has no plot(); run_all would crash on it"
    params = inspect.signature(mod.compute).parameters
    assert "n_seeds" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())
    required = [k for k, v in params.items()
                if v.default is v.empty and v.kind in (v.POSITIONAL_OR_KEYWORD, v.KEYWORD_ONLY)
                and k != "n_seeds"]
    assert not required, f"{name}.compute has required parameters {required}"


def test_prediction_ablation_plot_writes_a_figure(tmp_path):
    from experiments import exp61_prediction_ablation as E

    gens = list(E.GENERATORS)
    cfgs = ["full", "no_rule", "univ_only"]
    block = {g: {**{c: 0.5 for c in cfgs}, "std": {c: 0.05 for c in cfgs}} for g in gens}
    results = {"meta": {"chance": 1 / 16, "configs": cfgs, "generators": gens,
                        "sensors": {"strong": [0.95, 0.01], "typical": [0.8, 0.02]}},
               "sensors": {"strong": block, "typical": block}}
    out = E.plot(results, tmp_path / "exp61.png")
    assert out.exists() and out.stat().st_size > 0
