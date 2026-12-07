import time

import ray

from slime.observability.lightweight_debug import append_lightweight_debug
from slime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args
from slime.utils.misc import should_run_periodic_action
from slime.utils.mm_preprocess import enabled as mm_prefetch_enabled, validate_options as validate_mm_options
from train import _update_rollout_weights


# The framework supports other asynchronous approaches such as fully async (which is shown in examples/full_async).
def train(args):
    assert not args.colocate, "Colocation is not supported for async training."
    validate_mm_options(args)
    configure_logger()
    release_train = args.release_train
    # allocate the GPUs
    pgs = create_placement_groups(args)
    init_tracking(args)

    # create the rollout manager, with sglang engines inside.
    # need to initialize rollout manager first to calculate num_rollout
    rollout_manager, num_rollout_per_epoch = create_rollout_manager(args, pgs["rollout"])

    # create the actor and critic models
    actor_model, critic_model = create_training_models(args, pgs, rollout_manager)

    try:
        # Always push actor weights to rollout once weights are loaded.
        _update_rollout_weights(
            actor_model,
            rollout_manager,
            policy_version=args.start_rollout_id,
        )

        if args.check_weight_update_equal:
            ray.get(rollout_manager.check_weights.remote(action="compare"))

        # async train loop.
        rollout_data_next_future = rollout_manager.generate.remote(args.start_rollout_id)
        mixed_policy_episode = str(
            getattr(args, "polar_allow_mixed_policy_episode", False)
        ).strip().lower() in {"1", "true", "yes", "on"}
        for rollout_id in range(args.start_rollout_id, args.num_rollout):
            iteration_started = time.perf_counter()
            rollout_wait_started = iteration_started
            # Sync the last generation
            if rollout_data_next_future is not None:
                rollout_data_curr_ref = ray.get(rollout_data_next_future)
                if mm_prefetch_enabled(args):
                    # Do not retain the outer object after consuming its nested
                    # prepared refs, especially across a deferred checkpoint step.
                    rollout_data_next_future = None
            rollout_wait_finished = time.perf_counter()

            checkpoint_this_step = release_train or should_run_periodic_action(
                rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout
            )
            weight_update_this_step = bool(
                release_train
                or (rollout_id + 1) % args.update_weights_interval == 0
            )
            # A data-source checkpoint must be taken before generate(N+1) can
            # commit Frontier feedback N+1. The background Polar worker still
            # admits/runs the rolling remote lookahead; only result handoff is
            # deferred, so this barrier does not collapse it into a fixed wave.
            # Speculative selections remain non-exact and are discarded on resume.
            defer_next_rollout_until_after_update = bool(
                (
                    checkpoint_this_step
                    # The early pixel arm must precede the full generate RPC,
                    # and its snapshot must remain unconsumed during training.
                    # Keep this handoff boundary on *every* early-prefetch step,
                    # independently of how often native checkpoints are saved.
                    # Remote rolling lookahead and CPU snapshot work stay live.
                    or getattr(args, "mm_preprocess_early_next_batch", False)
                    # A macro-policy scheduler has a finite admission budget for
                    # the current serving snapshot. Starting the next generate()
                    # before publishing the new policy would wait forever on that
                    # closed budget. One-step async keeps its existing lookahead.
                    or (args.update_weights_interval > 1 and weight_update_this_step)
                )
                and args.rollout_global_dataset
                and rollout_id + 1 < args.num_rollout
            )

            # Full handoff waits at checkpoint or early-pixel boundaries; the
            # background Polar worker still executes its remote lookahead.
            if (
                rollout_id + 1 < args.num_rollout
                and not defer_next_rollout_until_after_update
            ):
                rollout_data_next_future = rollout_manager.generate.remote(rollout_id + 1)

            if (getattr(args, "mm_preprocess_early_next_batch", False)
                    and rollout_id + 1 < args.num_rollout):
                # Short arm RPC only. No future batch consumption/Frontier feedback.
                ray.get(rollout_manager.start_next_cpu_prepare.remote(rollout_id + 1), timeout=args.mm_preprocess_timeout)

            if release_train:
                actor_model.create()

            train_started = time.perf_counter()
            if mm_prefetch_enabled(args):
                from slime.ray.mm_preprocess import wait_prepared_shards

                try:
                    wait_prepared_shards(
                        rollout_data_curr_ref, rollout_id, args.mm_preprocess_timeout, args.mm_preprocess_run_id
                    )
                except BaseException:
                    actor_model.close_cpu_preprocess()
                    raise
            actor_trains = (not args.use_critic) or rollout_id >= args.num_critic_only_steps
            if args.use_critic:
                value_refs = critic_model.async_train(rollout_id, rollout_data_curr_ref)
                if actor_trains:
                    ray.get(actor_model.async_train(rollout_id, rollout_data_curr_ref, external_data=value_refs))
                else:
                    ray.get(value_refs)
            else:
                try:
                    ray.get(actor_model.async_train(rollout_id, rollout_data_curr_ref))
                except BaseException:
                    if mm_prefetch_enabled(args):
                        # Other GPU ranks may still be using current inputs. Stop
                        # future CPU producers instead of prematurely refunding credits.
                        actor_model.close_cpu_preprocess()
                    raise
            if mm_prefetch_enabled(args):
                from slime.ray.mm_preprocess import release_prepared_shards

                release_prepared_shards(rollout_data_curr_ref, args.mm_preprocess_timeout)
                rollout_data_curr_ref = None
            train_finished = time.perf_counter()

            save_started = time.perf_counter()
            if checkpoint_this_step:
                force_sync = release_train or rollout_id == args.num_rollout - 1
                if actor_trains:
                    actor_model.save_model(rollout_id, force_sync=force_sync)
                if args.use_critic:
                    critic_model.save_model(rollout_id, force_sync=force_sync)
                if args.rollout_global_dataset:
                    ray.get(rollout_manager.save.remote(rollout_id))
            save_finished = time.perf_counter()

            update_boundary_wait_ms = 0.0
            if weight_update_this_step:
                # Traditional episode-granular updates must wait for the complete
                # lookahead batch. Mixed-policy episodes deliberately keep that
                # batch live: the lifecycle closes admission and SGLang's request
                # gate, drains current readers, installs the new snapshot, then
                # lets the next GUI turn continue. Waiting here would turn the
                # rolling lookahead back into a fixed wave.
                if not mixed_policy_episode:
                    boundary_wait_started = time.perf_counter()
                    rollout_data_curr_ref = (
                        ray.get(rollout_data_next_future) if rollout_data_next_future is not None else None
                    )
                    update_boundary_wait_ms = (
                        time.perf_counter() - boundary_wait_started
                    ) * 1000.0
                    rollout_data_next_future = None
                _update_rollout_weights(
                    actor_model,
                    rollout_manager,
                    policy_version=rollout_id + 1,
                )
                if defer_next_rollout_until_after_update:
                    rollout_data_next_future = rollout_manager.generate.remote(
                        rollout_id + 1
                    )

            eval_started = time.perf_counter()
            if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
                ray.get(rollout_manager.eval.remote(rollout_id))
            eval_finished = time.perf_counter()
            append_lightweight_debug(
                {
                    "record_type": "async_iteration",
                    "component": "slime_async_driver",
                    "rollout_id": rollout_id,
                    "timing_ms": {
                        "rollout_wait": (rollout_wait_finished - rollout_wait_started) * 1000.0,
                        "train": (train_finished - train_started) * 1000.0,
                        "save": (save_finished - save_started) * 1000.0,
                        "update_boundary_rollout_wait": update_boundary_wait_ms,
                        "eval": (eval_finished - eval_started) * 1000.0,
                        "iteration_total": (eval_finished - iteration_started) * 1000.0,
                    },
                }
            )

        actor_model.disconnect_rollout_engines()
        ray.get(rollout_manager.dispose.remote())
        finish_tracking(args)
    finally:
        if mm_prefetch_enabled(args):
            # Includes errors in save, evaluation, weight update or receipt wait.
            try:
                if getattr(args, "mm_preprocess_early_next_batch", False):
                    ray.get(rollout_manager.close_early_cpu_prepare.remote(), timeout=args.mm_preprocess_timeout)
            except Exception:
                import logging
                logging.getLogger(__name__).exception("Early CPU cleanup failed; stopping owned producers")
            finally:
                actor_model.close_cpu_preprocess()


if __name__ == "__main__":
    args = parse_args()
    train(args)
