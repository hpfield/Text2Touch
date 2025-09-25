import gym
import isaacgym
import smg_gym
import torch
import cv2
import os
from omegaconf import OmegaConf
import numpy as np

import hydra
from hydra import compose, initialize
from hydra.core.hydra_config import HydraConfig

from isaacgymenvs.utils.utils import set_seed

from smg_gym.utils.rlgames_utils import rescale_actions

torch.set_printoptions(precision=4)

n_envs = 2
action_type = "static"
task = "allegro_gaiting"
deterministic = True

# --------------Load saved config and model-----------------------------
saved_model_path = '/home/qt21590/Documents/Proxjects/isaac_gym/smg_gym/smg_gym/rl_games_helpers/runs/allegro/augmented_grasp_init/good_contacts_2_hybrid_0'
onnx_path = os.path.join(
    saved_model_path, 'nn', 'allegro_gaiting.onnx'
)
# create hydra config if no config passed in
# reset current hydra config if already parsed (but not passed in here)
if HydraConfig.initialized():
	task = HydraConfig.get().runtime.choices['task']
	hydra.core.global_hydra.GlobalHydra.instance().clear()

with initialize(config_path="../ppo_adapt_helpers/cfg"):
	cfg = compose(config_name="config", overrides=[f"task={task}"])

#----------------------------- Edit config file------------------------------
cfg['task']['env']['num_envs'] = n_envs
# cfg['pipeline'] = 'cpu'
cfg['headless'] = False
cfg['test'] = False
# cfg['task']['on_evaluation'] = True

# Modality
# cfg['task']['env']['enable_vision_camera'] = True 
# cfg['task']['env']['vision_modality'] = 'rgb' 
# cfg['task']['env']['camera_img_height'] = 720
# cfg['task']['env']['camera_img_width'] =  1280
# cfg['task']['env']['contact_sensor_modality'] = 'rich_cpu'

# Object
cfg['task']['env']['obj_name'] = 'capsule'
# cfg['task']['env']['obj_name'] = 'box'
# cfg['task']['env']['obj_name'] = 'sphere'
# cfg['task']['env']['obj_name'] = 'pen'
# cfg['task']['env']['obj_name'] = 'rand'

# cfg['task']['env']['obj_dim'] = ''
cfg['task']['env']['obj_dim'] = [0.027, 0.005]

cfg['task']['env']['use_obj_urdf'] = False
cfg['task']['env']['obj_urdf'] = 'cylinder'
cfg['task']['rand_params']['rand_obj_set_name'] = '90_45_90_10k'

cfg['task']['env']['use_sim_pd_control'] = True
cfg['task']['env']['use_cached_control_param'] = False
cfg['task']['env']['control_param_path'] = 'sim_pd_control_sim_param_thumb'

# Task
cfg['task']['env']['use_cached_grasps'] = False
cfg['task']['env']['cached_grasp_name'] = 'rand_gravity_pos_inw'
# cfg['task']['env']['default_pivot_axel'] = [0.0, 1.0, 0.0]
# cfg['task']['env']['default_pivot_axel'] = [-0.5, -0.5, 0.7071]

cfg['task']['rand_params']['rand_hand_orn'] = False
# cfg['task']['rand_params']['rand_hand_joints'] = False
# cfg['task']['rand_params']['rand_obj_init_pos'] = True
# cfg['task']['rand_params']['rand_obj_init_orn'] = False

cfg['task']['rand_params']['rand_obj_dim'] = False
cfg['task']['rand_params']['use_dim_list'] = False
cfg['task']['rand_params']['rand_obj_urdf'] = False
# cfg['task']['rand_params']['rand_forces'] = True
# cfg['task']['rand_params']['hand_gravity_forces'] = True
# cfg['task']['rand_params']['rand_obj_com'] = True
# cfg['task']['rand_params']['rand_obj_mass'] = True 
# cfg['task']['rand_params']['rand_obj_scale'] = True
# cfg['task']['rand_params']['force_obj_mass_scale'] = 0.0
# cfg['task']['rand_params']["rand_gravity"] = True
# cfg['task']['rand_params']["rand_gravity_freq"] = 100

# cfg['task']['rand_params']['rand_pivot_axel'] = 'object_cardinal'
# cfg['task']['rand_params']['rand_pivot_axel_limit'] = 0.7

# cfg['task']['rand_params']['rand_disturbances'] = False
# cfg['task']['rand_params']['disturbance_force_prob'] = 0.1
# cfg['task']['rand_params']['disturbance_force_scale'] = 0.2

# --------------------- Evaluate agent using onnx model --------------------------------
set_seed(cfg['seed'])

envs = smg_gym.make(
	task=task, 
	num_envs=n_envs, 
	sim_device="cuda:0",
	rl_device="cuda:0",
	graphics_device_id=0,
	cfg=cfg,
)

# Run environment
print("Observation space is", envs.observation_space)
print("Action space is", envs.action_space)
print("Number of observation is", envs._num_observations)
print("Number of states is", envs._num_states)
print("Running task: ", task)

# obj_dims = np.array(envs.obj_dims)
# print('Obj radius: ', obj_dims[:, 0])
# print('Obj width: ', obj_dims[:, 1])

obs = envs.reset()

print('hand_joint after reset env 0, ', envs.hand_joint_pos[0])
print('Obj pose after reset env 0, ', envs.obj_base_pos[0], envs.obj_base_orn[0])

while True:
	if action_type == "random":	
		action = envs.sample_actions() # Random actions
	elif action_type == "static":
		action = envs.zero_actions() # No actions
		# action[:, 8:12] = torch.tensor([1.0, 1.0, 1.0, 1.0])
	else:
		msg = "Invalid action type {}.".format(action_type)
		raise ValueError(msg)
	
	obs, reward, done, info = envs.step(action)

