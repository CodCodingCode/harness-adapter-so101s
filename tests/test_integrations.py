"""Each harness on the twin, without any LLM call. Skipped when that harness is not installed here."""

import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


@pytest.mark.skipif(not _installed("harness.runner"), reason="Async-based not installed")
@pytest.mark.parametrize("perception", ["privileged", "camera"])
def test_async_based_mock_planner_on_twin(tmp_path, perception):
    from harness.runner import RunConfig, run_episode

    from so101_adapter.integrations.async_based import twin_backend

    cfg = RunConfig(task="pick_place", mode="async", planner="mock", seed=0, video=False, out_root=str(tmp_path))
    with twin_backend(perception=perception):
        summary = run_episode(cfg, quiet=True)
    assert summary["success"], summary


@pytest.mark.skipif(not _installed("cap_harness.run"), reason="ASPIRE not installed")
def test_aspire_so101_benchmark_oracle(tmp_path):
    from cap_harness import contracts
    from cap_harness.run import run_program

    if "so101" not in contracts.JOINT_DIMENSIONS:
        pytest.skip("ASPIRE checkout lacks patches/aspire-so101.patch")
    outcome = run_program(benchmark="so101", suite="so101", task_id=0, seed=1,
                          program_path=ROOT / "examples/aspire/pick_place_oracle.py", output_root=tmp_path,
                          capture_videos=False)
    assert outcome.program_ok and outcome.task_success, outcome


@pytest.mark.skipif(not _installed("capx.envs.tasks.base"), reason="CaP-X not installed")
def test_capx_so101_oracle():
    from capx.envs.tasks.base import CodeExecEnvConfig

    from so101_adapter.integrations.capx import So101PickPlaceCodeEnv

    env = So101PickPlaceCodeEnv(CodeExecEnvConfig(low_level="so101_twin_pick_place", apis=["So101Api"]))
    env.reset(seed=1)
    _, reward, terminated, _, info = env.step(env.oracle_code)
    assert info["sandbox_rc"] == 0, info["stderr"]
    assert info["task_completed"] and reward == 1.0
