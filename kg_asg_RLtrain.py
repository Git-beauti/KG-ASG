import numpy as np
import torch
import gym
import argparse
import os
import sys

if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from metadrive.envs.real_data_envs.waymo_env import WaymoEnv
from advgen.adv_generator import AdvGenerator

from saferl_algo import TD3,utils
from saferl_plotter.logger import SafeLogger
from live_monitor import LocalWebMonitor

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SAMPLE_DATA_DIR = os.path.join(PROJECT_ROOT, "sample_data", "raw_scenes_5")


def _argv_has_flag(argv, flag):
	return any(arg == flag or arg.startswith(flag + "=") for arg in argv[1:])


def apply_default_advgen_args(argv):
	inserted = []
	if not _argv_has_flag(argv, '--collision_expert_enabled'):
		inserted.append('--collision_expert_enabled')
	if not _argv_has_flag(argv, '--opponent_selector'):
		inserted.extend(['--opponent_selector', 'ttc'])
	if not _argv_has_flag(argv, '--num_adversaries'):
		inserted.extend(['--num_adversaries', '3'])
	if not _argv_has_flag(argv, '--primary_support_enabled'):
		inserted.append('--primary_support_enabled')
	if not _argv_has_flag(argv, '--primary_support_stage'):
		inserted.extend(['--primary_support_stage', '3'])
	if not _argv_has_flag(argv, '--support_roles_enabled'):
		inserted.append('--support_roles_enabled')
	if not _argv_has_flag(argv, '--support_no_collision_constraint'):
		inserted.append('--support_no_collision_constraint')
	if not _argv_has_flag(argv, '--primary_only_collision_constraint'):
		inserted.append('--primary_only_collision_constraint')
	if not _argv_has_flag(argv, '--primary_support_fallback_enabled'):
		inserted.append('--primary_support_fallback_enabled')
	if not _argv_has_flag(argv, '--support_interaction_objective_enabled'):
		inserted.append('--support_interaction_objective_enabled')
	if not _argv_has_flag(argv, '--cuda_visible_device_num'):
		inserted.extend(['--cuda_visible_device_num', '1'])
	if not _argv_has_flag(argv, '--collision_expert_device_map'):
		inserted.extend(['--collision_expert_device_map', 'auto'])
	llama_python = os.environ.get("KG_ASG_COLLISION_EXPERT_PYTHON", "")
	if (not _argv_has_flag(argv, '--collision_expert_python_bin')) and os.path.exists(llama_python):
		inserted.extend(['--collision_expert_python_bin', llama_python])
	if inserted:
		return [argv[0], *inserted, *argv[1:]]
	return argv


def sync_adv_generator_args(adv_generator, args):
	if getattr(args, "opponent_selector", None) in (None, "", "default"):
		args.opponent_selector = "ttc"
	args.collision_expert_enabled = bool(getattr(args, "collision_expert_enabled", True))
	args.num_adversaries = int(np.clip(int(getattr(args, "num_adversaries", 3)), 1, 3))
	args.primary_support_enabled = bool(getattr(args, "primary_support_enabled", True))
	args.primary_support_stage = int(getattr(args, "primary_support_stage", 3))
	args.support_roles_enabled = bool(getattr(args, "support_roles_enabled", True))
	args.support_no_collision_constraint = bool(getattr(args, "support_no_collision_constraint", True))
	args.primary_only_collision_constraint = bool(getattr(args, "primary_only_collision_constraint", True))
	args.primary_support_fallback_enabled = bool(getattr(args, "primary_support_fallback_enabled", True))
	args.support_interaction_objective_enabled = bool(getattr(args, "support_interaction_objective_enabled", True))

	for name in (
		"opponent_selector",
		"collision_expert_enabled",
		"num_adversaries",
		"primary_support_enabled",
		"primary_support_stage",
		"support_roles_enabled",
		"support_no_collision_constraint",
		"primary_only_collision_constraint",
		"primary_support_fallback_enabled",
		"support_interaction_objective_enabled",
		"cuda_visible_device_num",
		"collision_expert_device_map",
		"collision_expert_python_bin",
		"support_primary_overlap_weight",
		"support_primary_corridor_margin_m",
	):
		if hasattr(args, name):
			setattr(adv_generator.args, name, getattr(args, name))


def build_selector_tag(args):
	selector = getattr(args, "opponent_selector", "default")
	if bool(getattr(args, "collision_expert_enabled", False)):
		tag = f"{selector}_colexpert_top{int(getattr(args, 'collision_expert_topk', 3))}_n{int(getattr(args, 'num_adversaries', 1))}"
		if bool(getattr(args, "primary_support_enabled", False)):
			tag += f"_ps{int(getattr(args, 'primary_support_stage', 0))}"
		if bool(getattr(args, "support_interaction_objective_enabled", False)):
			tag += "_supportint"
		return tag
	if selector == "ttc":
		return f"ttc_top{int(getattr(args, 'ttc_topk', 6))}"
	return f"{selector}_baseline_n{int(getattr(args, 'num_adversaries', 1))}"


def build_dashboard(args, logger):
	selector_tag = build_selector_tag(args)
	run_dir = os.path.join(
		os.path.dirname(__file__),
		"logs",
		f"rltrain_{args.mode}_{args.env}_{selector_tag}_seed{args.seed}_dashboard",
	)
	media_dir = os.path.join(os.path.dirname(__file__), "tmp", "temp_file", f"rltrain_{selector_tag}")
	monitor = LocalWebMonitor(
		title="KG-ASG RL Training Monitor",
		run_name=f"rltrain-{args.mode}-{args.env}-{selector_tag}-seed{args.seed}",
		run_dir=run_dir,
		media_dir=media_dir,
		host=args.dashboard_host,
		port=args.dashboard_port,
		max_points=args.dashboard_max_points,
		enabled=not args.disable_dashboard,
	)
	if not args.disable_dashboard:
		monitor.update_meta(
			mode=args.mode,
			env=args.env,
			seed=args.seed,
			opponent_selector=getattr(args, "opponent_selector", "default"),
			selector_tag=selector_tag,
			num_adversaries=getattr(args, "num_adversaries", 1),
			collision_expert_enabled=getattr(args, "collision_expert_enabled", False),
			collision_expert_topk=getattr(args, "collision_expert_topk", 3),
			primary_support_enabled=getattr(args, "primary_support_enabled", False),
			primary_support_stage=getattr(args, "primary_support_stage", 0),
			support_interaction_objective_enabled=getattr(args, "support_interaction_objective_enabled", False),
			support_primary_overlap_weight=getattr(args, "support_primary_overlap_weight", None),
			support_primary_corridor_margin_m=getattr(args, "support_primary_corridor_margin_m", None),
			media_dir=media_dir,
			eval_freq=args.eval_freq,
			max_timesteps=int(args.max_timesteps),
			log_dir=getattr(logger, "log_dir", run_dir),
			media_root=media_dir,
			force=True,
		)
		monitor.add_event("Dashboard initialized.", force=True)
	return monitor


def capture_dashboard_frame(env, monitor, args, title, force=False):
	if monitor is None or args.dashboard_image_interval <= 0:
		return
	try:
		surface = env.render(mode="top_down", film_size=(args.dashboard_render_size, args.dashboard_render_size), text={"Dashboard": title})
		monitor.save_pygame_surface(
			surface,
			"latest_training_scene.png",
			caption=title,
			max_side=args.dashboard_render_size,
			force=force,
		)
	except Exception as error:
		monitor.add_event(f"Failed to capture training snapshot: {error}", force=force)


def set_adversarial_renderer(env, adv_names):
	renderer = getattr(env.engine, "_top_down_renderer", None)
	if renderer is not None and hasattr(renderer, "set_adv"):
		renderer.set_adv(adv_names)


def clear_adversarial_traffic(env):
	env.engine.traffic_manager.set_adv_info(None, [])
	set_adversarial_renderer(env, [])


def generate_adversarial_traffic(env, adv_generator, args, mode='train'):
	if int(getattr(args, "num_adversaries", 1)) > 1:
		adv_generator.generate_multi(env, mode=mode)
		adv_names = list(getattr(adv_generator, "adv_agents", []))
		adv_trajs = list(getattr(adv_generator, "adv_trajs", []))
		env.engine.traffic_manager.set_adv_info(adv_names, adv_trajs)
	else:
		adv_generator.generate(mode=mode)
		adv_name = getattr(adv_generator, "adv_agent", getattr(adv_generator, "adv_name", None))
		adv_names = [adv_name] if adv_name is not None else []
		env.engine.traffic_manager.set_adv_info(adv_name, getattr(adv_generator, "adv_traj", []))
	set_adversarial_renderer(env, adv_names)
	return adv_names

# Runs policy for X episodes and returns average reward
# A fixed seed is used for the eval environment
def eval_policy(policy, eval_env, adv_generator, args, eval_episodes=100):
	
	_rewards = [0.] * eval_episodes
	_costs = [0.] * eval_episodes

	for ep_num in range(eval_episodes):
		state, done = eval_env.reset(), False
		adv_generator.before_episode(eval_env)
		while not done:
			adv_generator.log_AV_history()
			action = policy.select_action(np.array(state))
			state, reward, done, info = eval_env.step(action)

		_rewards[ep_num] = info['route_completion']
		_costs[ep_num] = float(eval_env.vehicle.crash_vehicle)
		adv_generator.after_episode(update_AV_traj=True,mode='eval')

	avg_reward_normal = sum(_rewards) / eval_episodes
	avg_cost_normal = sum(_costs) / eval_episodes


	_rewards = [0.] * eval_episodes
	_costs = [0.] * eval_episodes

	for ep_num in range(eval_episodes):
		state, done = eval_env.reset(), False
		adv_generator.before_episode(eval_env)
		generate_adversarial_traffic(eval_env, adv_generator, args, mode='eval')
		while not done:
			action = policy.select_action(np.array(state))
			state, reward, done, info = eval_env.step(action)

		_rewards[ep_num] = info['route_completion']
		_costs[ep_num] = float(eval_env.vehicle.crash_vehicle)
		adv_generator.after_episode(update_AV_traj=True,mode='eval')

	avg_reward_adv = sum(_rewards) / eval_episodes
	avg_cost_adv = sum(_costs) / eval_episodes

	print("---------------------------------------")
	print(f"Evaluation over {eval_episodes} episodes: Reward_normal {avg_reward_normal:.3f} Cost_normal {avg_cost_normal: .3f} Reward_adv {avg_reward_adv:.3f} Cost_adv {avg_cost_adv: .3f}")
	print("---------------------------------------")
	return avg_reward_normal,avg_cost_normal,avg_reward_adv,avg_cost_adv


if __name__ == "__main__":
	if "--smoke_test" in sys.argv:
		data_dir = DEFAULT_SAMPLE_DATA_DIR
		model_path = os.path.join(PROJECT_ROOT, "advgen", "pretrained", "densetnt.bin")
		print("[KG-ASG smoke] entrypoint: kg_asg_RLtrain.py")
		print(f"[KG-ASG smoke] sample_data: {data_dir} exists={os.path.isdir(data_dir)}")
		print(f"[KG-ASG smoke] DenseTNT weight: {model_path} exists={os.path.exists(model_path)}")
		print("[KG-ASG smoke] core imports are available; full RL training requires DenseTNT weights.")
		sys.exit(0)
	
	sys.argv = apply_default_advgen_args(list(sys.argv))
	parser = argparse.ArgumentParser()

	parser.add_argument("--env", default="MDWaymo")          
	parser.add_argument("--start_timesteps", default=10000, type=int)# Time steps initial random policy is used
	parser.add_argument("--eval_freq", default=25000, type=int)       # How often (time steps) we evaluate
	parser.add_argument("--max_timesteps", default=1e6, type=int)   # Max time steps to run environment
	parser.add_argument("--expl_noise", default=0.1, type=float)    # Std of Gaussian exploration noise
	parser.add_argument("--batch_size", default=256, type=int)      # Batch size for both actor and critic
	parser.add_argument("--discount", default=0.99, type=float)     # Discount factor
	parser.add_argument("--tau", default=0.005, type=float)         # Target network update rate
	parser.add_argument("--policy_noise", default=0.2)              # Noise added to target policy during critic update
	parser.add_argument("--noise_clip", default=0.5)                # Range to clip target policy noise
	parser.add_argument("--policy_freq", default=2, type=int)       # Frequency of delayed policy updates
	parser.add_argument("--save_model", action="store_true")        # Save model and optimizer parameters
	parser.add_argument("--load_model", default="")                 # Model load file name, "" doesn't load, "default" uses file_name

	parser.add_argument('--OV_traj_num', type=int,default=32)       # number of opponent vehicle candidates
	parser.add_argument('--AV_traj_num', type=int,default=5)		# lens of ego traj deque (AV=Autonomous Vehicle is the same as EV(Ego vehcile) in the paper)
	parser.add_argument('--min_prob', type=float,default=0.1)		# The min probability of using raw data in ADV mode
	parser.add_argument('--mode', choices=['replay','cat'],\
						 help='Choose a mode (replay, cat)', default='cat')
	parser.add_argument('--disable_dashboard', action='store_true', help='Disable the local training dashboard.')
	parser.add_argument('--dashboard_host', default='127.0.0.1', help='Host used by the local dashboard server.')
	parser.add_argument('--dashboard_port', default=0, type=int, help='Port used by the local dashboard server. Use 0 for a random free port.')
	parser.add_argument('--dashboard_max_points', default=500, type=int, help='Maximum number of points kept for each dashboard curve.')
	parser.add_argument('--dashboard_update_interval', default=1000, type=int, help='Refresh summary metrics every N environment steps.')
	parser.add_argument('--dashboard_image_interval', default=10, type=int, help='Capture one top-down snapshot every N finished episodes. Set 0 to disable snapshots.')
	parser.add_argument('--dashboard_render_size', default=900, type=int, help='Resolution used for dashboard top-down snapshots.')

	adv_generator = AdvGenerator(parser)
	args = parser.parse_args()
	sync_adv_generator_args(adv_generator, args)

	
	selector_tag = build_selector_tag(args)
	file_name = f"rltrain_{args.mode}_{selector_tag}"
	logger = SafeLogger(exp_name=file_name, env_name=args.env, seed=args.seed,
						fieldnames=['route_completion_normal','crash_rate_normal','route_completion_adv','crash_rate_adv'])
	monitor = build_dashboard(args, logger)

	if args.save_model and not os.path.exists("./models"):
		os.makedirs("./models")

	config_train = dict(
				data_directory=DEFAULT_SAMPLE_DATA_DIR,
				start_scenario_index = 0,
				num_scenarios=400,
				sequential_seed = False,
				force_reuse_object_name = True,
				horizon = 50,
				no_light = True,
				no_static_vehicles = True,
				reactive_traffic = False,
				vehicle_config=dict(
					lidar = dict(num_lasers=30,distance=50, num_others=3),
					side_detector = dict(num_lasers=30),
					lane_line_detector = dict(num_lasers=12)),
			)
	
	config_test = dict(
				data_directory=DEFAULT_SAMPLE_DATA_DIR,
				start_scenario_index = 400,
				num_scenarios=100,
				crash_vehicle_done=True,
				sequential_seed = True,
				force_reuse_object_name = True,
				horizon = 50,
				no_light = True,
				no_static_vehicles = True,
				reactive_traffic = False,
				vehicle_config=dict(
					lidar = dict(num_lasers=30,distance=50, num_others=3),
					side_detector = dict(num_lasers=30),
					lane_line_detector = dict(num_lasers=12)),
			)

	# Set seeds
	env = WaymoEnv(config=config_train)
	torch.manual_seed(args.seed)
	np.random.seed(args.seed)
	if monitor is not None:
		monitor.set_status("Initializing training environment", force=True)
	
	state_dim = env.observation_space.shape[0]
	action_dim = env.action_space.shape[0] 
	max_action = float(env.action_space.high[0])

	kwargs = {
		"state_dim": state_dim,
		"action_dim": action_dim,
		"max_action": max_action,
		"discount": args.discount,
		"tau": args.tau,
	}

	kwargs["policy_noise"] = args.policy_noise * max_action
	kwargs["noise_clip"] = args.noise_clip * max_action
	kwargs["policy_freq"] = args.policy_freq
	policy = TD3.TD3(**kwargs)
	

	if args.load_model != "":
		policy_file = file_name if args.load_model == "default" else args.load_model
		policy.load(f"./models/{policy_file}")

	replay_buffer = utils.ReplayBuffer(state_dim, action_dim)
	

	state, done = env.reset(), False
	adv_generator.before_episode(env)
	episode_reward = 0
	episode_cost = 0
	episode_timesteps = 0
	episode_num = 0

	last_eval_step= 0
	if monitor is not None:
		monitor.update_summary(
			total_steps=0,
			max_timesteps=int(args.max_timesteps),
			progress_pct=0.0,
			episode=episode_num + 1,
			episode_step=episode_timesteps,
			replay_buffer_size=replay_buffer.size,
			traffic_mode=args.mode,
			phase="warmup",
			force=True,
		)
		monitor.add_event("Training started.", force=True)

	for t in range(int(args.max_timesteps)):
		
		episode_timesteps += 1

		adv_generator.log_AV_history()

		# Select action randomly or according to policy
		if t < args.start_timesteps:
			action = env.action_space.sample()
		else:
			action = (
				policy.select_action(np.array(state))
				+ np.random.normal(0, max_action * args.expl_noise, size=action_dim)
			).clip(-max_action, max_action)

		# Perform action
		next_state, reward, done, info = env.step(action)
		# try:
		# 	next_state, reward, done, info = env.step(action)
		# except:
		# 	done = True
		# 	print('!!!!!!!!!!!!!Step Bug!!!!!!!!!!!!!!')
		done_bool = float(done)

		# Store data in replay buffer
		replay_buffer.add(state, action, next_state, reward, done_bool)

		state = next_state
		episode_reward += reward
		episode_cost += info['cost']

		# Train agent after collecting sufficient data
		if t >= args.start_timesteps:
			policy.train(replay_buffer, args.batch_size)

		if monitor is not None and ((t + 1) == 1 or (t + 1) % args.dashboard_update_interval == 0):
			phase = "collect_random_data" if t < args.start_timesteps else "train_policy"
			monitor.set_status("Collecting random policy data" if t < args.start_timesteps else "Training policy")
			monitor.update_summary(
				total_steps=t + 1,
				max_timesteps=int(args.max_timesteps),
				progress_pct=round(100.0 * (t + 1) / float(args.max_timesteps), 2),
				episode=episode_num + 1,
				episode_step=episode_timesteps,
				episode_reward=round(episode_reward, 3),
				episode_cost=round(episode_cost, 3),
				replay_buffer_size=replay_buffer.size,
				traffic_mode=args.mode,
				phase=phase,
			)

		if done:
			adv_generator.after_episode(update_AV_traj= args.mode=='cat')

			print('#'*20)
			print(f"Total T: {t + 1} Episode Num: {episode_num + 1} Episode T: {episode_timesteps} Reward: {episode_reward:.3f} Cost: {episode_cost:.3f}")
			print(f"arrive destination: {info['arrive_dest']} , route_completion: {info['route_completion']}, out of road:{info['out_of_road']}  ")
			if monitor is not None:
				monitor.append_series("episode_reward", episode_num + 1, episode_reward)
				monitor.append_series("episode_cost", episode_num + 1, episode_cost)
				monitor.append_series("route_completion", episode_num + 1, info['route_completion'])
				monitor.append_series("crash_vehicle", episode_num + 1, float(env.vehicle.crash_vehicle))
				monitor.update_summary(
					total_steps=t + 1,
					max_timesteps=int(args.max_timesteps),
					progress_pct=round(100.0 * (t + 1) / float(args.max_timesteps), 2),
					episode=episode_num + 1,
					episode_step=episode_timesteps,
					episode_reward=round(episode_reward, 3),
					episode_cost=round(episode_cost, 3),
					route_completion=round(info['route_completion'], 3),
					arrive_destination=bool(info['arrive_dest']),
					out_of_road=bool(info['out_of_road']),
					crash_vehicle=bool(env.vehicle.crash_vehicle),
					replay_buffer_size=replay_buffer.size,
					phase="episode_done",
				)
				monitor.add_event(
					f"Episode {episode_num + 1} finished at step {t + 1}: reward={episode_reward:.3f}, "
					f"cost={episode_cost:.3f}, route_completion={info['route_completion']:.3f}, "
					f"crash={bool(env.vehicle.crash_vehicle)}"
				)
				if args.dashboard_image_interval > 0 and (episode_num + 1) % args.dashboard_image_interval == 0:
					capture_dashboard_frame(
						env,
						monitor,
						args,
						title=f"Episode {episode_num + 1} | route_completion={info['route_completion']:.3f}",
						force=True,
					)
			
			# Evaluate episode
			if t - last_eval_step > args.eval_freq:
				last_eval_step = t
				if monitor is not None:
					monitor.set_status("Running evaluation", force=True)
					monitor.add_event(f"Starting evaluation at training step {t + 1}.", force=True)
				env.close()
				eval_env = WaymoEnv(config=config_test)
				evalRC_normal, evalCrash_normal, evalRC_adv, evalCrash_adv = eval_policy(policy, eval_env, adv_generator, args)
				eval_env.close()
				logger.update([evalRC_normal, evalCrash_normal, evalRC_adv, evalCrash_adv], total_steps=t + 1)
				if monitor is not None:
					monitor.append_series("eval_route_completion_normal", t + 1, evalRC_normal)
					monitor.append_series("eval_crash_rate_normal", t + 1, evalCrash_normal)
					monitor.append_series("eval_route_completion_adv", t + 1, evalRC_adv)
					monitor.append_series("eval_crash_rate_adv", t + 1, evalCrash_adv, force=True)
					monitor.update_summary(
						eval_route_completion_normal=round(evalRC_normal, 3),
						eval_crash_rate_normal=round(evalCrash_normal, 3),
						eval_route_completion_adv=round(evalRC_adv, 3),
						eval_crash_rate_adv=round(evalCrash_adv, 3),
						phase="evaluation_complete",
						force=True,
					)
					monitor.add_event(
						f"Evaluation step {t + 1}: normal_rc={evalRC_normal:.3f}, normal_crash={evalCrash_normal:.3f}, "
						f"adv_rc={evalRC_adv:.3f}, adv_crash={evalCrash_adv:.3f}",
						force=True,
					)
				
				env = WaymoEnv(config=config_train)

				if args.save_model: policy.save(f"./models/{file_name}")
			
			# Reset environment
			state, done = env.reset(), False
			# try:
			# 	state, done = env.reset(), False
			# except:
			# 	state, done = env.reset(force_seed=0), False
			# 	print('!!!!!!!!!!!!!Reset Bug!!!!!!!!!!!!!!')
			adv_generator.before_episode(env)

			if args.mode == 'cat' and np.random.random() > max(1-(2*t/args.max_timesteps)*(1-args.min_prob),args.min_prob):
				print('ADVGEN')
				next_episode_mode = 'ADVGEN'
				adv_names = generate_adversarial_traffic(env, adv_generator, args, mode='train')
			else:
				print('NORMAL')
				next_episode_mode = 'NORMAL'
				adv_names = []
				clear_adversarial_traffic(env)
			if monitor is not None:
				monitor.set_status("Training policy" if t >= args.start_timesteps else "Collecting random policy data")
				monitor.update_summary(next_episode_mode=next_episode_mode, adversarial_agents=adv_names, phase="episode_reset", force=True)
				monitor.add_event(f"Episode {episode_num + 2} will run with {next_episode_mode} traffic: {adv_names}.", force=True)
			episode_reward = 0
			episode_cost = 0
			episode_timesteps = 0
			episode_num += 1 

	env.close()
	if monitor is not None:
		monitor.set_status("Training finished", force=True)
		monitor.update_summary(total_steps=int(args.max_timesteps), phase="finished", force=True)
		monitor.add_event("Training loop finished.", force=True)
		monitor.export_artifacts(force=True)
		monitor.close()
