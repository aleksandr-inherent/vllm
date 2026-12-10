# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

from vllm.utils import random_uuid

if TYPE_CHECKING:
    from vllm.v1.engine.core import EngineCore


def prepare(engine: "EngineCore", release_weights: bool) -> None:
    """Release engine memory and communicators for a process checkpoint."""
    if release_weights:
        engine._reset_caches()
        if engine.vllm_config.model_config.checkpoint_verify_weights:
            engine._checkpoint_weight_checksums = engine.compute_weight_checksums()
        # Level 1 would move the weights to pinned host memory, which the
        # checkpoint still contains and which is not freed after the restore.
        engine.model_executor.sleep(2)
    else:
        engine.release_kv_cache_memory()
    # The scheduler-side connector stops first and restarts last.
    if (kv_connector := engine.scheduler.get_kv_connector()) is not None:
        kv_connector.checkpoint_prepare()
    engine.collective_rpc("checkpoint_prepare")
    engine.collective_rpc("synchronize_device")


def restore(
    engine: "EngineCore",
    release_weights: bool,
    kv_engine_id: str | None,
) -> None:
    """Restore communicators and memory released by `prepare`."""
    args: tuple[str, ...] = ()
    if (kv_transfer_config := engine.vllm_config.kv_transfer_config) is not None:
        # New KV engine to avoid caching on peers
        engine_id = f"{kv_engine_id}_{random_uuid()}"
        kv_transfer_config.engine_id = engine_id
        args = (engine_id,)
    engine.collective_rpc("checkpoint_restore", args=args)
    if (kv_connector := engine.scheduler.get_kv_connector()) is not None:
        kv_connector.checkpoint_restore()
    if release_weights:
        engine.model_executor.wake_up(["weights"])
        engine.collective_rpc("reload_weights")
        if (expected := engine._checkpoint_weight_checksums) is not None:
            check_weights(expected, engine.compute_weight_checksums())
    engine.wake_up(["kv_cache"])


def check_weights(
    expected: list[dict[str, str]], reloaded: list[dict[str, str]]
) -> None:
    """Raise when reloaded parameter digests differ from those released."""
    before = {k: v for worker in expected for k, v in worker.items()}
    after = {k: v for worker in reloaded for k, v in worker.items()}
    differ = sorted(
        k for k in before.keys() | after.keys() if before.get(k) != after.get(k)
    )
    if differ:
        raise RuntimeError(
            f"{len(differ)} of {len(before)} parameters reloaded for a process "
            f"checkpoint differ from those released, e.g. {differ[:5]}"
        )
