# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight verification across a process checkpoint that releases the weights."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.v1.engine import checkpoint_resources

BEFORE = [{"tp0:a": "1", "tp0:draft.b": "2"}, {"tp1:a": "3"}]


def make_engine(verify: bool, digests: list[list[dict[str, str]]]) -> MagicMock:
    engine = MagicMock()
    engine.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(checkpoint_verify_weights=verify),
        kv_transfer_config=None,
    )
    engine.scheduler.get_kv_connector.return_value = None
    engine._checkpoint_weight_checksums = None
    engine.compute_weight_checksums.side_effect = digests
    return engine


def test_digests_are_taken_before_the_weights_are_released():
    engine = make_engine(True, [BEFORE])
    checkpoint_resources.prepare(engine, release_weights=True)
    names = [name for name, *_ in engine.method_calls]
    assert names.index("compute_weight_checksums") < names.index("model_executor.sleep")
    assert engine._checkpoint_weight_checksums == BEFORE


def test_identical_reloaded_weights_restore():
    engine = make_engine(True, [BEFORE, [dict(w) for w in BEFORE]])
    checkpoint_resources.prepare(engine, release_weights=True)
    checkpoint_resources.restore(engine, release_weights=True, kv_engine_id=None)
    engine.collective_rpc.assert_any_call("reload_weights")


@pytest.mark.parametrize(
    "reloaded",
    [
        [{"tp0:a": "1", "tp0:draft.b": "X"}, {"tp1:a": "3"}],
        [{"tp0:a": "1"}, {"tp1:a": "3"}],
        [{"tp0:a": "1", "tp0:draft.b": "2"}, {"tp1:a": "3", "tp1:c": "4"}],
    ],
    ids=["changed", "missing", "extra"],
)
def test_different_reloaded_weights_fail_the_restore(reloaded):
    engine = make_engine(True, [BEFORE, reloaded])
    checkpoint_resources.prepare(engine, release_weights=True)
    with pytest.raises(RuntimeError, match="1 of 3 parameters reloaded"):
        checkpoint_resources.restore(engine, release_weights=True, kv_engine_id=None)


def test_without_verification_no_digests_are_taken():
    engine = make_engine(False, [])
    checkpoint_resources.prepare(engine, release_weights=True)
    checkpoint_resources.restore(engine, release_weights=True, kv_engine_id=None)
    engine.compute_weight_checksums.assert_not_called()
