import os
import argparse
import json
import sys
import numpy as np
import math
from tqdm import trange
import time

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from metadrive.envs.real_data_envs.waymo_env import WaymoEnv
from metadrive.policy.replay_policy import ReplayEgoCarPolicy
from advgen.adv_generator import AdvGenerator
from live_monitor import LocalWebMonitor

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SAMPLE_DATA_DIR = os.path.join(PROJECT_ROOT, "sample_data", "raw_scenes_5")


def build_selector_tag(args):
    selector = getattr(args, "opponent_selector", "default")
    if bool(getattr(args, "collision_expert_enabled", False)):
        tag = f"{selector}_colexpert_top{int(getattr(args, 'collision_expert_topk', 3))}_n{int(getattr(args, 'num_adversaries', 1))}"
        if bool(getattr(args, "primary_support_enabled", False)):
            tag += f"_ps{int(getattr(args, 'primary_support_stage', 0))}"
        if bool(getattr(args, "support_interaction_objective_enabled", False)):
            tag += "_supportint"
        return tag
    return f"{selector}_baseline_n{int(getattr(args, 'num_adversaries', 1))}"


def build_dashboard(args):
    selector_tag = build_selector_tag(args)
    run_dir = os.path.join(
        os.path.dirname(__file__),
        "logs",
        f"advgen_{selector_tag}_seed{args.seed if hasattr(args, 'seed') else 0}_{int(time.time())}",
    )
    media_dir = os.path.join(os.path.dirname(__file__), "tmp", "temp_file", selector_tag)
    monitor = LocalWebMonitor(
        title="KG-ASG Scenario Generation Monitor",
        run_name=f"kg-asg-advgen-{selector_tag}",
        run_dir=run_dir,
        media_dir=media_dir,
        host=args.dashboard_host,
        port=args.dashboard_port,
        max_points=args.dashboard_max_points,
        enabled=not args.disable_dashboard,
    )
    if not args.disable_dashboard:
        monitor.update_meta(
            total_scenarios=args.num_scenarios,
            data_directory=args.data_directory,
            opponent_selector=getattr(args, "opponent_selector", "default"),
            selector_tag=selector_tag,
            val2_window_sec=getattr(args, "val2_window_sec", None),
            val2_step_interval=getattr(args, "val2_step_interval", None),
            val2_topk=getattr(args, "val2_topk", 1),
            val2_pick_strategy=getattr(args, "val2_pick_strategy", "risk_only"),
            media_dir=media_dir,
            frame_interval=args.dashboard_frame_interval,
            media_root=media_dir,
            force=True,
        )
        monitor.add_event("Adversarial scenario dashboard initialized.", force=True)
    return monitor


def maybe_capture_frame(monitor, surface, args, caption, scene_index, frame_index, force=False):
    if monitor is None or surface is None or args.dashboard_frame_interval <= 0:
        return
    monitor.save_pygame_surface(
        surface,
        "latest_advgen_scene.png",
        caption=caption,
        max_side=args.dashboard_image_size,
        force=force,
        scene_index=scene_index,
        frame_index=frame_index,
    )


def init_replay_only_episode(adv_generator, env):
    adv_generator.env = env
    adv_generator.ego_traj = []
    adv_generator.ego_prob = 1.0
    adv_generator.adv_traj = []
    adv_generator.adv_name = None
    adv_generator.ego_vel = []
    adv_generator.ego_heading = []


def positive_mask(record, key, default=1.0):
    value = record.get(key, default)
    if value is None:
        value = default
    return float(value) > 0


def to_jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


if __name__ == '__main__':
    argv = list(sys.argv)
    if "--smoke_test" in argv:
        data_dir = DEFAULT_SAMPLE_DATA_DIR
        model_path = os.path.join(PROJECT_ROOT, "advgen", "pretrained", "densetnt.bin")
        print("[KG-ASG smoke] entrypoint: kg_asg_advgen.py")
        print(f"[KG-ASG smoke] sample_data: {data_dir} exists={os.path.isdir(data_dir)}")
        print(f"[KG-ASG smoke] DenseTNT weight: {model_path} exists={os.path.exists(model_path)}")
        print("[KG-ASG smoke] core imports are available; full generation requires DenseTNT weights.")
        sys.exit(0)

    def _has_flag(flag):
        return any(arg == flag or arg.startswith(flag + "=") for arg in argv[1:])
    inserted = []
    if not _has_flag('--collision_expert_enabled'):
        inserted.append('--collision_expert_enabled')
    if not _has_flag('--opponent_selector'):
        inserted.extend(['--opponent_selector', 'ttc'])
    if not _has_flag('--num_adversaries'):
        inserted.extend(['--num_adversaries', '3'])
    if not _has_flag('--primary_support_enabled'):
        inserted.append('--primary_support_enabled')
    if not _has_flag('--primary_support_stage'):
        inserted.extend(['--primary_support_stage', '3'])
    if not _has_flag('--support_roles_enabled'):
        inserted.append('--support_roles_enabled')
    if not _has_flag('--support_no_collision_constraint'):
        inserted.append('--support_no_collision_constraint')
    if not _has_flag('--primary_only_collision_constraint'):
        inserted.append('--primary_only_collision_constraint')
    if not _has_flag('--primary_support_fallback_enabled'):
        inserted.append('--primary_support_fallback_enabled')
    if not _has_flag('--support_interaction_objective_enabled'):
        inserted.append('--support_interaction_objective_enabled')
    if not _has_flag('--cuda_visible_device_num'):
        inserted.extend(['--cuda_visible_device_num', '1'])
    if not _has_flag('--collision_expert_device_map'):
        inserted.extend(['--collision_expert_device_map', 'auto'])
    llama_python = os.environ.get("KG_ASG_COLLISION_EXPERT_PYTHON", "")
    if (not _has_flag('--collision_expert_python_bin')) and os.path.exists(llama_python):
        inserted.extend(['--collision_expert_python_bin', llama_python])
    if inserted:
        sys.argv = [argv[0], *inserted, *argv[1:]]

    parser = argparse.ArgumentParser()
    parser.add_argument('--OV_traj_num', type=int,default=32)
    parser.add_argument('--AV_traj_num', type=int,default=1)
    parser.add_argument('--num_scenarios', type=int, default=500)
    parser.add_argument('--data_directory', default=DEFAULT_SAMPLE_DATA_DIR)
    parser.add_argument('--disable_dashboard', action='store_true', help='Disable the local generation dashboard.')
    parser.add_argument('--dashboard_host', default='127.0.0.1', help='Host used by the local dashboard server.')
    parser.add_argument('--dashboard_port', default=0, type=int, help='Port used by the local dashboard server. Use 0 for a random free port.')
    parser.add_argument('--dashboard_max_points', default=500, type=int, help='Maximum number of points kept for each dashboard curve.')
    parser.add_argument('--dashboard_frame_interval', default=10, type=int, help='Save one dashboard snapshot every N rendered steps. Set 0 to disable snapshots.')
    parser.add_argument('--dashboard_image_size', default=960, type=int, help='Maximum side length of saved dashboard snapshots.')
    parser.add_argument('--results_json', default=None, help='Optional path to save experiment summary JSON.')
    adv_generator = AdvGenerator(parser)

    args = parser.parse_args()
    # Make the default entrypoint use the collision expert + TTC + multi-adversary pipeline.
    if getattr(args, "opponent_selector", None) in (None, "", "default"):
        args.opponent_selector = "ttc"
    args.collision_expert_enabled = True
    args.num_adversaries = int(np.clip(int(getattr(args, "num_adversaries", 3)), 1, 3))
    args.primary_support_enabled = bool(getattr(args, "primary_support_enabled", True))
    args.primary_support_stage = int(getattr(args, "primary_support_stage", 3))
    args.support_roles_enabled = bool(getattr(args, "support_roles_enabled", True))
    args.support_no_collision_constraint = bool(getattr(args, "support_no_collision_constraint", True))
    args.primary_only_collision_constraint = bool(getattr(args, "primary_only_collision_constraint", True))
    args.primary_support_fallback_enabled = bool(getattr(args, "primary_support_fallback_enabled", True))
    args.support_interaction_objective_enabled = bool(getattr(args, "support_interaction_objective_enabled", True))
    adv_generator.args.opponent_selector = args.opponent_selector
    adv_generator.args.collision_expert_enabled = args.collision_expert_enabled
    adv_generator.args.num_adversaries = args.num_adversaries
    adv_generator.args.primary_support_enabled = args.primary_support_enabled
    adv_generator.args.primary_support_stage = args.primary_support_stage
    adv_generator.args.support_roles_enabled = args.support_roles_enabled
    adv_generator.args.support_no_collision_constraint = args.support_no_collision_constraint
    adv_generator.args.primary_only_collision_constraint = args.primary_only_collision_constraint
    adv_generator.args.primary_support_fallback_enabled = args.primary_support_fallback_enabled
    adv_generator.args.support_interaction_objective_enabled = args.support_interaction_objective_enabled
    for name in (
        "disable_rule_constraints",
        "disable_roadway_candidate_filter",
        "disable_roadway_acceptance_constraint",
        "disable_other_vehicle_collision_constraint",
        "disable_physical_repair_bounds",
    ):
        if hasattr(args, name):
            setattr(adv_generator.args, name, getattr(args, name))
    adv_generator.args.cuda_visible_device_num = args.cuda_visible_device_num
    adv_generator.args.collision_expert_device_map = args.collision_expert_device_map
    adv_generator.args.collision_expert_python_bin = args.collision_expert_python_bin
    monitor = build_dashboard(args)

    extra_args = dict(mode="top_down", film_size=(2200, 2200))

    env = WaymoEnv(
            {
                "agent_policy": ReplayEgoCarPolicy,
                "reactive_traffic": False,
                "use_render": False,
                "data_directory": args.data_directory,
                "num_scenarios": args.num_scenarios,
                "force_reuse_object_name" :True,
                "sequential_seed": True,
                "vehicle_config":dict(show_navi_mark=False,show_dest_mark=False,)
            }
        )

    attack_cnt = 0
    time_cost = 0.
    scene_records = []
    if monitor is not None:
        monitor.set_status("Initializing adversarial scenario generation", force=True)
        monitor.update_summary(
            current_scenario=0,
            total_scenarios=args.num_scenarios,
            attack_success_rate=0.0,
            avg_compute_time_sec=0.0,
            phase="startup",
            force=True,
        )

    pbar = trange(args.num_scenarios)
    for i in pbar:
      scenario_index = i + 1
      saved_frame_index = 0
      if monitor is not None:
        monitor.set_status(f"Scenario {i + 1}/{args.num_scenarios}: replay raw scene", force=True)
        monitor.update_summary(
            current_scenario=i + 1,
            total_scenarios=args.num_scenarios,
            phase="replay_raw_scene",
            attack_success_rate=round(attack_cnt / max(i, 1), 3) if i > 0 else 0.0,
            avg_compute_time_sec=round(time_cost / max(i, 1), 3) if i > 0 else 0.0,
            force=True,
        )

      ######################## First Round : log the normal scenario ########################
      env.reset(force_seed=i)
      
      ### first round
      done = False
      ep_timestep = 0
      init_replay_only_episode(adv_generator, env)

      if monitor is not None:
        surface = env.render(**extra_args)
        saved_frame_index += 1
        maybe_capture_frame(
            monitor,
            surface,
            args,
            caption=f"Scenario {i + 1} raw scene",
            scene_index=scenario_index,
            frame_index=saved_frame_index,
            force=True,
        )


      while True:
        adv_generator.log_AV_history()    # log the ego car's states at every step
        o, r, done, info = env.step([1.0, 0.]) # replace it with your own controller
        ep_timestep += 1
        if monitor is not None and args.dashboard_frame_interval > 0 and (
            ep_timestep == 1 or ep_timestep % args.dashboard_frame_interval == 0
        ):
          surface = env.render(**extra_args,text={'Replay': 'Raw Scenario'})
          saved_frame_index += 1
          maybe_capture_frame(
              monitor,
              surface,
              args,
              caption=f"Scenario {i + 1} raw replay | step {ep_timestep}",
              scene_index=scenario_index,
              frame_index=saved_frame_index,
          )
          monitor.update_summary(
              current_scenario=i + 1,
              phase="replay_raw_scene",
              episode_step=ep_timestep,
          )
        if done:
          adv_generator.after_episode()   # post-processing after each episode
          break
      
      
      ################ Second Round : create the adversarial counterpart #####################
      
      env.reset(force_seed=i)
      env.vehicle.ego_crash_flag = False
      done = False
      ep_timestep = 0

      t0 = time.time()
      if monitor is not None:
        monitor.set_status(f"Scenario {i + 1}/{args.num_scenarios}: generating adversarial traffic", force=True)
    ## second round
      adv_generator.generate_multi(env)   # Sequential adversarial generation with expert-guided candidate planning
      env.engine.traffic_manager.set_adv_info(adv_generator.adv_agents, adv_generator.adv_trajs)
      adv_names = list(getattr(adv_generator, "adv_agents", [])) or [getattr(adv_generator, "adv_agent", None)]
      env.engine._top_down_renderer.set_adv(adv_names)
      
      t1 = time.time()
      time_cost += t1 - t0
      current_generate_info = dict(getattr(adv_generator, "last_generate_info", {}) or {})
      if monitor is not None:
        monitor.add_event(
            f"Scenario {i + 1}: adversarial trajectory generated in {t1 - t0:.3f}s.",
            force=True,
        )
        monitor.update_summary(
            current_scenario=i + 1,
            phase="run_adversarial_scene",
            latest_compute_time_sec=round(t1 - t0, 3),
            avg_compute_time_sec=round(time_cost / (i + 1), 3),
            force=True,
        )
      
      while True:
        o, r, done, info = env.step([1.0, 0.]) # replace it with your own controller
        ep_timestep += 1
        crash = env.vehicle.ego_crash_flag
        if monitor is not None and (
            (args.dashboard_frame_interval > 0 and (ep_timestep == 1 or ep_timestep % args.dashboard_frame_interval == 0))
            or crash
        ):
          surface = env.render(**extra_args,text={'Generate': 'Safety-Critical Scenario'})
          saved_frame_index += 1
          maybe_capture_frame(
              monitor,
              surface,
              args,
              caption=f"Scenario {i + 1} adversarial scene | step {ep_timestep}",
              scene_index=scenario_index,
              frame_index=saved_frame_index,
              force=crash,
          )
          monitor.update_summary(
              current_scenario=i + 1,
              phase="run_adversarial_scene",
              episode_step=ep_timestep,
          )
        if done or crash:
          if crash:
            attack_cnt += 1
          scene_record = dict(
              scene_index=i,
              crashed=bool(crash),
              compute_time_sec=float(t1 - t0),
              selected_adv_traj_id=current_generate_info.get("selected_adv_traj_id"),
              selected_adv_min_distance=current_generate_info.get("selected_adv_min_distance"),
              selected_legality_mask=current_generate_info.get("selected_legality_mask"),
              selected_signal_mask=current_generate_info.get("selected_signal_mask"),
              selected_collision_proxy=current_generate_info.get("selected_collision_proxy"),
              selected_collision_any=current_generate_info.get("selected_collision_any"),
              collision_proxy_any=current_generate_info.get("collision_proxy_any"),
              collision_proxy_max=current_generate_info.get("collision_proxy_max"),
              collision_expert_enabled=bool(current_generate_info.get("collision_expert_enabled")),
              accepted_adv_agents=current_generate_info.get("accepted_adv_agents"),
              accepted_adversary_count=current_generate_info.get("accepted_adversary_count"),
              planned_adversary_count=current_generate_info.get("planned_adversary_count"),
              multi_adversary_sequence=current_generate_info.get("multi_adversary_sequence"),
              scene_planning_info=current_generate_info.get("scene_planning_info"),
              primary_support_enabled=bool(current_generate_info.get("primary_support_enabled")),
              primary_support_stage=current_generate_info.get("primary_support_stage"),
              primary_opponent_id=current_generate_info.get("primary_opponent_id"),
              support_opponent_ids=current_generate_info.get("support_opponent_ids"),
              role_assignments=current_generate_info.get("role_assignments"),
              target_collision_mode=current_generate_info.get("target_collision_mode"),
              conflict_window_sec=current_generate_info.get("conflict_window_sec"),
              primary_support_schema_valid=current_generate_info.get("primary_support_schema_valid"),
              primary_support_fallback_used=current_generate_info.get("primary_support_fallback_used"),
              primary_support_fallback_reason=current_generate_info.get("primary_support_fallback_reason"),
              primary_promotion_info=current_generate_info.get("primary_promotion_info"),
              primary_collision_occurred=current_generate_info.get("primary_collision_occurred"),
              support_collision_occurred=current_generate_info.get("support_collision_occurred"),
              multiple_collision_occurred=current_generate_info.get("multiple_collision_occurred"),
              support_interaction_objective_enabled=bool(getattr(args, "support_interaction_objective_enabled", False)),
          )
          post_smooth_info = current_generate_info.get("post_smooth_info") or {}
          if post_smooth_info:
            scene_record.update(
                post_smooth_enabled=bool(post_smooth_info.get("enabled")),
                post_smooth_applied=bool(post_smooth_info.get("applied")),
                post_smooth_kept=bool(post_smooth_info.get("kept")),
                post_smooth_reverted=bool(post_smooth_info.get("reverted")),
                raw_collision_proxy=(post_smooth_info.get("raw_metrics") or {}).get("collision_proxy"),
                smooth_collision_proxy=(post_smooth_info.get("smooth_metrics") or {}).get("collision_proxy"),
                raw_max_accel=(post_smooth_info.get("raw_dynamics") or {}).get("max_accel"),
                smooth_max_accel=(post_smooth_info.get("smooth_dynamics") or {}).get("max_accel"),
                raw_max_jerk=(post_smooth_info.get("raw_dynamics") or {}).get("max_jerk"),
                smooth_max_jerk=(post_smooth_info.get("smooth_dynamics") or {}).get("max_jerk"),
                raw_max_lateral_accel=(post_smooth_info.get("raw_dynamics") or {}).get("max_lateral_accel"),
                smooth_max_lateral_accel=(post_smooth_info.get("smooth_dynamics") or {}).get("max_lateral_accel"),
                raw_future_max_accel=(post_smooth_info.get("raw_future_dynamics") or {}).get("max_accel"),
                smooth_future_max_accel=(post_smooth_info.get("smooth_future_dynamics") or {}).get("max_accel"),
                raw_future_max_jerk=(post_smooth_info.get("raw_future_dynamics") or {}).get("max_jerk"),
                smooth_future_max_jerk=(post_smooth_info.get("smooth_future_dynamics") or {}).get("max_jerk"),
                raw_future_max_lateral_accel=(post_smooth_info.get("raw_future_dynamics") or {}).get("max_lateral_accel"),
                smooth_future_max_lateral_accel=(post_smooth_info.get("smooth_future_dynamics") or {}).get("max_lateral_accel"),
            )
          scene_records.append(scene_record)
          adv_generator.after_episode()    # post-processing after each episode
          pbar.set_postfix(avg_attack_success_rate=attack_cnt/(i+1),avg_compute_time=time_cost/(i+1)) # benchmarking the attack success rate and computational time
          if monitor is not None:
            attack_success_rate = attack_cnt / (i + 1)
            avg_compute_time = time_cost / (i + 1)
            monitor.append_series("attack_success_rate", i + 1, attack_success_rate)
            monitor.append_series("avg_compute_time_sec", i + 1, avg_compute_time, force=True)
            monitor.update_summary(
                current_scenario=i + 1,
                total_scenarios=args.num_scenarios,
                phase="scenario_complete",
                scenario_result="crash" if crash else "safe",
                attack_count=attack_cnt,
                attack_success_rate=round(attack_success_rate, 3),
                avg_compute_time_sec=round(avg_compute_time, 3),
                force=True,
            )
            monitor.add_event(
                f"Scenario {i + 1} completed with result={'crash' if crash else 'safe'} | "
                f"success_rate={attack_success_rate:.3f} | avg_compute_time={avg_compute_time:.3f}s",
                force=True,
            )
          break

    env.close()
    if args.results_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.results_json)), exist_ok=True)
        selected_min_distances = [
            record["selected_adv_min_distance"] for record in scene_records
            if record.get("selected_adv_min_distance") is not None
        ]
        selected_collision_proxies = [
            record["selected_collision_proxy"] for record in scene_records
            if record.get("selected_collision_proxy") is not None
        ]
        summary = dict(
            num_scenarios=len(scene_records),
            attack_count=int(attack_cnt),
            attack_success_rate=float(attack_cnt / max(len(scene_records), 1)),
            avg_compute_time_sec=float(time_cost / max(len(scene_records), 1)),
            generated_collision_proxy_rate=float(np.mean([bool(r.get("collision_proxy_any")) for r in scene_records])) if scene_records else 0.0,
            selected_collision_any_rate=float(np.mean([bool(r.get("selected_collision_any")) for r in scene_records])) if scene_records else 0.0,
            legality_pass_rate=float(np.mean([positive_mask(r, "selected_legality_mask", 1.0) for r in scene_records])) if scene_records else 0.0,
            signal_pass_rate=float(np.mean([positive_mask(r, "selected_signal_mask", 1.0) for r in scene_records])) if scene_records else 0.0,
            avg_selected_min_distance=float(np.mean(selected_min_distances)) if selected_min_distances else None,
            avg_selected_collision_proxy=float(np.mean(selected_collision_proxies)) if selected_collision_proxies else None,
            post_smooth_enabled=bool(args.post_smooth_adv_traj),
            post_smooth_kept_rate=float(np.mean([bool(r.get("post_smooth_kept")) for r in scene_records])) if scene_records else 0.0,
            post_smooth_reverted_rate=float(np.mean([bool(r.get("post_smooth_reverted")) for r in scene_records])) if scene_records else 0.0,
            scene_records=scene_records,
        )
        with open(args.results_json, "w", encoding="utf-8") as f:
            json.dump(to_jsonable(summary), f, indent=2)
    if monitor is not None:
        monitor.set_status("Adversarial scenario generation finished", force=True)
        monitor.update_summary(
            current_scenario=args.num_scenarios,
            total_scenarios=args.num_scenarios,
            phase="finished",
            attack_count=attack_cnt,
            attack_success_rate=round(attack_cnt / max(args.num_scenarios, 1), 3),
            avg_compute_time_sec=round(time_cost / max(args.num_scenarios, 1), 3),
            force=True,
        )
        monitor.add_event("Generation loop finished.", force=True)
        monitor.export_artifacts(force=True)
        monitor.close()
