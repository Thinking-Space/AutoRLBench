import time

import ray

from slime.observability.lightweight_debug import append_lightweight_debug
from slime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args
from slime.utils.misc import should_run_periodic_action


def _update_rollout_weights(actor_model, rollout_manager, policy_version: int) -> None:
    """Synchronize serving weights inside rollout lifecycle hooks.

    The prepare hook may stop new episode admission and wait for already admitted
    episodes to finish on their old policy.  Only a successful weight update
    advances the rollout policy version; failures run the abort hook so admission
    and generation are not left paused.
    """
    total_started = time.perf_counter()
    prepare_started = total_started
    ray.get(rollout_manager.prepare_policy_update.remote(policy_version))
    prepare_finished = time.perf_counter()
    try:
        actor_model.update_weights()
        # The distributed updater publishes version ``policy_version + 1`` to
        # every SGLang engine.  Treat the multi-engine update as committed only
        # after all workers acknowledge that exact version.  Otherwise the
        # lifecycle aborts before rollout admission is reopened.
        expected_serving_version = str(int(policy_version) + 1)
        serving_versions = ray.get(
            rollout_manager.get_updatable_engine_weight_versions.remote()
        )
        if not serving_versions:
            raise RuntimeError("weight update completed without an updatable rollout engine")
        mismatches = [
            f"engine {index}: {version!r}"
            for index, version in enumerate(serving_versions)
            if str(version) != expected_serving_version
        ]
        if mismatches:
            raise RuntimeError(
                "serving weight-version commit failed; "
                f"expected {expected_serving_version!r}; " + ", ".join(mismatches)
            )
        update_finished = time.perf_counter()
        # Mixed-policy updaters deliberately stay paused until this verified
        # lifecycle commit resumes the engines and publishes the new frontier.
        ray.get(rollout_manager.finish_policy_update.remote(policy_version))
        finish_finished = time.perf_counter()
    except BaseException as update_error:
        update_failed = time.perf_counter()
        try:
            ray.get(rollout_manager.abort_policy_update.remote(policy_version))
        except BaseException as abort_error:
            update_error.add_note(f"rollout policy-update abort hook also failed: {abort_error}")
        abort_finished = time.perf_counter()
        append_lightweight_debug(
            {
                "record_type": "policy_update",
                "component": "slime_driver",
                "policy_version": policy_version,
                "status": "failed",
                "error_type": type(update_error).__name__,
                "expected_serving_weight_version": str(int(policy_version) + 1),
                "timing_ms": {
                    "quiesce_and_prepare": (prepare_finished - prepare_started) * 1000.0,
                    "weight_update_until_error": (update_failed - prepare_finished) * 1000.0,
                    "abort_and_resume": (abort_finished - update_failed) * 1000.0,
                    "total": (abort_finished - total_started) * 1000.0,
                },
            }
        )
        raise
    append_lightweight_debug(
        {
            "record_type": "policy_update",
            "component": "slime_driver",
            "policy_version": policy_version,
            "status": "succeeded",
            "expected_serving_weight_version": expected_serving_version,
            "observed_serving_weight_versions": [str(version) for version in serving_versions],
            "timing_ms": {
                "quiesce_and_prepare": (prepare_finished - prepare_started) * 1000.0,
                "weight_update": (update_finished - prepare_finished) * 1000.0,
                "finish_and_resume": (finish_finished - update_finished) * 1000.0,
                "total": (finish_finished - total_started) * 1000.0,
            },
        }
    )


def train(args):
    if getattr(args, "mm_preprocess_mode", "actor") != "actor":
        raise ValueError("node-prefetch is supported by train_async.py, not the synchronous driver")
    configure_logger()
    release_train = args.release_train

    # allocate the GPUs
    pgs = create_placement_groups(args)
    init_tracking(args)

    # create the rollout manager, with sglang engines inside.
    # need to initialize rollout manager first to calculate num_rollout
    rollout_manager, num_rollout_per_epoch = create_rollout_manager(args, pgs["rollout"])

    actor_model, critic_model = create_training_models(args, pgs, rollout_manager)

    if args.offload_rollout and not release_train:
        ray.get(rollout_manager.onload_weights.remote())

    # Always push actor weights to rollout once weights are loaded.
    _update_rollout_weights(
        actor_model,
        rollout_manager,
        policy_version=args.start_rollout_id,
    )

    if args.check_weight_update_equal:
        ray.get(rollout_manager.check_weights.remote(action="compare"))

    if args.offload_rollout:
        ray.get(rollout_manager.onload_kv.remote())

    # special case for eval-only
    if args.num_rollout == 0 and args.eval_interval is not None:
        ray.get(rollout_manager.eval.remote(rollout_id=0))

    def offload_train(actor_trains_this_step):
        # Each model auto-offloads after train() when offload_train is set,
        # so we only need clear_memory for the non-offload case.
        if not args.offload_train:
            if not args.use_critic or actor_trains_this_step:
                actor_model.clear_memory()
            else:
                critic_model.clear_memory()

    # train loop.
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        if args.eval_interval is not None and rollout_id == 0 and not args.skip_eval_before_train:
            ray.get(rollout_manager.eval.remote(rollout_id))

        rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))

        if args.offload_rollout:
            ray.get(rollout_manager.offload.remote())

        if release_train:
            actor_model.create()

        actor_trains = (not args.use_critic) or rollout_id >= args.num_critic_only_steps
        if args.use_critic:
            value_refs = critic_model.async_train(rollout_id, rollout_data_ref)
            if actor_trains:
                ray.get(actor_model.async_train(rollout_id, rollout_data_ref, external_data=value_refs))
            else:
                ray.get(value_refs)
        else:
            ray.get(actor_model.async_train(rollout_id, rollout_data_ref))

        if release_train or should_run_periodic_action(
            rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout
        ):
            force_sync = release_train or rollout_id == args.num_rollout - 1
            if actor_trains:
                actor_model.save_model(rollout_id, force_sync=force_sync)
            if args.use_critic:
                critic_model.save_model(rollout_id, force_sync=force_sync)
            if args.rollout_global_dataset:
                ray.get(rollout_manager.save.remote(rollout_id))

        offload_train(actor_trains)
        if args.offload_rollout and not release_train:
            ray.get(rollout_manager.onload_weights.remote())
        _update_rollout_weights(
            actor_model,
            rollout_manager,
            policy_version=rollout_id + 1,
        )

        if args.offload_rollout:
            ray.get(rollout_manager.onload_kv.remote())

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
            ray.get(rollout_manager.eval.remote(rollout_id))

    actor_model.disconnect_rollout_engines()
    ray.get(rollout_manager.dispose.remote())
    finish_tracking(args)


if __name__ == "__main__":
    args = parse_args()
    train(args)
