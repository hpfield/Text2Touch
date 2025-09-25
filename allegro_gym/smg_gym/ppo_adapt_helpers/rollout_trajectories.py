"""
python rollout_trajectories.py task=allegro_gaiting test=True headless=False train.ppo.write_stats=False \
task.rand_params.rand_forces=True \
task.sim.gravity.0=0.0 task.sim.gravity.1=0.0 task.sim.gravity.2=0.0 \
pipeline=cpu

# Rolling out stage 1 policy
python rollout_trajectories.py task=allegro_gaiting test=True headless=False train.ppo.write_stats=False \
checkpoint=runs/rand_axis/tune_real_5/saved_param_cma_pd_noise/stage1_nn/best.pth \

# Rolling out stage 2 policy
python rollout_trajectories.py task=allegro_gaiting test=True headless=False \
task.history_obs=True \
train.algo=ProprioAdapt train.ppo.trainable_modules=prioprio_adapt_policy \
train.ppo.proprio_adapt=True \
train.ppo.write_stats=False \
checkpoint=runs/rand_axis/test_real/rand_hand_orn_01_deg_test/force_pose/prioprio_adapt_policy_stage2_nn/best.pth
"""

# need to import isaacgym before torch
import isaacgym

import pandas as pd
import cv2
from pathlib import Path
from ast import literal_eval
import numpy as np
import os
import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from hydra.utils import to_absolute_path
from termcolor import cprint

from isaacgymenvs.utils.reformat import omegaconf_to_dict, print_dict
from isaacgymenvs.utils.utils import set_seed, set_np_formatting
from isaacgym.torch_utils import to_torch

from smg_gym.utils.ppo_adapt_utils.ppo.ppo import PPO
from smg_gym.utils.ppo_adapt_utils.padapt.padapt import ProprioAdapt
from smg_gym.tasks import task_map 
from smg_gym.ppo_adapt_helpers.gaiting_param import init_obj_pos, init_ob_orn, init_joint_pos

from ipdb import set_trace

@hydra.main(config_name="config", config_path="./cfg")
def launch_trajectory_checker(config: DictConfig):

    # ensure checkpoints can be specified as relative paths
    if config.checkpoint:
        config.checkpoint = to_absolute_path(config.checkpoint)

        # Get config file saved in checkpoint
        config_name = os.path.join(Path(config.checkpoint).parent.parent, 'config.yaml')
        config_old = OmegaConf.load(
            config_name
        )
        config.task.enabled_obs = config_old.task.enabled_obs
        config.task.enabled_priv_obs = config_old.task.enabled_priv_obs
        config.task.enabled_history_obs = config_old.task.enabled_history_obs

    # set numpy formatting for printing only
    set_np_formatting()

    # sets seed. if seed is -1 will pick a random one
    # config.seed = set_seed(config.seed)
    config.seed = set_seed(1)

    # Set config settings for rollout
    config.task.env.num_envs = 1
    config.task.env.enable_vision_camera = True
    config.task.asymmetric_obs = True

    config.task.env.obj_dim = [0.029, 0.007]
    config.task.env.use_cached_grasps = False       # False if want to use default grasps
    config.task.curriculum.gravity_curriculum.active = False 
    config.task.env.use_cached_control_param = False
    config.task.env.control_param_path = "sim_pd_control_sim_param_thumb"

    # Task setup (turn off randomization)
    config.task.env.default_pivot_axel = [0.0, 0.0, 1.0]
    config.task.rand_params.rand_pivot_axel = 'none'
    config.task.rand_params.rand_hand_orn = False
    config.task.rand_params.rand_obj_dim = False
    config.task.rand_params.use_dim_list = False
    config.task.rand_params.rand_obj_mass = False
    config.task.rand_params.rand_obj_com = False
    config.task.rand_params.rand_joint_noise = 0.0
    config.task.rand_params.rand_contact_pose_noise = 0.0
    config.task.rand_params.rand_fingertip_pos_noise = 0.0
    config.task.rand_params.rand_fingertip_orn_noise = 0.0
    config.task.rand_params.rand_disturbances = False
    config.task.rand_params.rand_pd_gain_noise = False
    config.task.rand_params.rand_actions_noise = False

    # action_type = "static"
    action_type = "none"
    record_video = True

    cfg_dict = omegaconf_to_dict(config)
    print_dict(cfg_dict)

    cprint('Start Building the Environment', 'green', attrs=['bold'])
    env = task_map[config.task_name](
        cfg=omegaconf_to_dict(config.task),
        sim_device=config.sim_device,
        graphics_device_id=config.graphics_device_id,
        headless=config.headless,
    )

    # Set predefined starting point
    if not config.task.env.use_cached_grasps:
        env._robot_limits["joint_pos"].default = torch.tensor([0.0482,  1.1886,  0.5068, 0.2981,  1.1374,  0.9452,  0.3797, 0.2190,
                                                                -0.0530,  0.9571,  0.3619,  0.2413, -0.0964,  1.2997,  0.3909,  0.3454],  
                                                                dtype=torch.float, device=env.device)
        default_obj_pos_handframe =  torch.tensor([0.1280, -0.0032, -0.0074], dtype=torch.float, device=env.device)
        env.default_obj_pos = env.frame_to_world_pos(default_obj_pos_handframe.unsqueeze(0),
                                                        frame_pos=env.default_hand_pos.unsqueeze(0),
                                                        frame_orn=env.default_hand_orn.unsqueeze(0))[0]
        env.default_obj_pos_handframe = default_obj_pos_handframe.repeat(env.num_envs, 1)
        env.default_obj_orn = torch.tensor((-0.0414, -0.0450,  0.9959, -0.0662),  dtype=torch.float, device=env.device)

    output_dif = os.path.join('runs', config.train.ppo.output_name)
    os.makedirs(output_dif, exist_ok=True)

    agent = eval(config.train.algo)(env, output_dif, full_config=config)
    if action_type not in ['use_csv_actions', 'static', 'random']:
        if config.checkpoint:
            cprint(f'Loading checkpoint from {config.checkpoint}', 'green', attrs=['bold'])
            agent.restore_test(config.train.load_path)
        else:
            raise ValueError('No checkpoint specified for testing with policy mode.')

    simple_run_agent(agent, action_type=action_type, record_video=record_video)
    # agent.test()

def simple_run_agent(agent, action_type='random', record_video=True):

    root_data_dir = '/home/max-yang/Documents/Projects/allegro/smg_gym/smg_gym/ppo_adapt_helpers/analysis'
    # root_data_dir = '/home/qt21590/Documents/Projects/isaac_gym/smg_gym/smg_gym/ppo_adapt_helpers/analysis'
    save_dir_name = 'trajectory_sample'
    save_dir = os.path.join(root_data_dir, 'trajectories', save_dir_name)
    os.makedirs(save_dir, exist_ok=True)

    # Saved directory for trajectory file
    save_rollout_name = 'sim_rollout'
    csv_filename = os.path.join(
        save_dir,
        save_rollout_name + '.csv'
    )
    
    # Video writer for the simulation video 
    output_file = os.path.join(
        save_dir,
        save_rollout_name + '.mp4'
    )

    def add_to_csv(obses, actions, row_counter):
        df.loc[row_counter] = [
            list(actions[0, :].cpu().numpy()),                      # clipped action from controller (16)
            list(obses[0, 0:16].cpu().numpy()),                     # joint pos (16)
            list(obses[0, 16:32].cpu().numpy()),                    # joint vel (16)
            list(obses[0, 32:48].cpu().numpy()),                    # joint eff (16)
            list(obses[0, 48:60].cpu().numpy()),                    # fingertip pos (12)
            list(obses[0, 60:76].cpu().numpy()),                    # fingertip orn (16)
            list(obses[0, 76:92].cpu().numpy()),                    # latest action (16)
            list(obses[0, 92:96].cpu().numpy()),                    # bool_tip_contacts (4)
            list(obses[0, 96:108].cpu().numpy()),                   # net_tip_contact_forces (12)
            list(obses[0, 108:112].cpu().numpy()),                  # net tip contact force mags (4)
            list(np.rad2deg(obses[0, 112:120].cpu().numpy())),      # tip_contact_pose (8)
            list(obses[0, 120:123].cpu().numpy()),                  # object_pos (3)
            list(obses[0, 123:127].cpu().numpy()),                  # object_orn (4)
        ]

    if action_type == 'use_csv_actions':
        ref_df_name = os.path.join(
            root_data_dir,
            'joint_trajectories',
            'isaacgym_proprio_random_repeat.csv'
        )
        ref_df = pd.read_csv(ref_df_name)
        ref_df['actions'] = ref_df['actions'].apply(lambda x: literal_eval(x))
        max_steps = len(ref_df) - 1
    else:
        max_steps = 200

    df = pd.DataFrame(
        columns=['actions', 'joint_pos', 'joint_vel', 'joint_eff', 'fingertip_pos', 'fingertip_orn', 'latest_action', 
                 "bool_tip_contacts", "net_tip_contact_forces", "net_tip_contact_force_mags", "tip_contact_pose", 
                 "object_pos", "object_orn"]
    )
    row_counter = 0

    def get_actions(obs_dict):
        if action_type == 'use_csv_actions':
            actions = to_torch(ref_df.loc[row_counter]['actions'], dtype=torch.float, device=agent.device).unsqueeze(0)
        elif action_type == 'random':
            actions = agent.env.sample_actions() # Random actions
        elif action_type == 'static':
            actions = agent.env.zero_actions() 
        else:
            actions, _ = agent.get_action(obs_dict)
            actions = torch.clamp(actions, -1.0, 1.0)
        return actions
    
    # Vdeo properties
    if record_video:
        fps = 20  
        frame_size = (256, 256)  
        fourcc = cv2.VideoWriter_fourcc(*'MP4V')
        video_writer = cv2.VideoWriter(output_file, fourcc, fps, frame_size)

    agent.set_eval()
    obs_dict = agent.env.reset()
    obs = obs_dict['obs']
    states = obs_dict['states']
    rendered_img = agent.env.view_camera_images()

    print('hand_joint outside at env 0, ', agent.env.hand_joint_pos[0])
    print('Obj pose outside env 0, ', agent.env.obj_base_pos[0], agent.env.obj_base_orn[0])

    # Add initial observation
    actions = get_actions(obs_dict)
    add_to_csv(states, actions, row_counter)
    if record_video:
        video_writer.write(rendered_img)
    row_counter += 1

    for n in range(max_steps):

        actions = get_actions(obs_dict)
        obs_dict, r, done, info = agent.env.step(actions)
        obs = obs_dict['obs']
        states = obs_dict['states']
        rendered_img = agent.env.view_camera_images()

        add_to_csv(states, actions, row_counter)
        if record_video:
            video_writer.write(rendered_img)
        row_counter += 1

        if done[0]:
            break

    print('Episode ended after {} steps.'.format(n))

    # save data
    print(f'Saving Data to {csv_filename}')
    df.to_csv(csv_filename, index=False)
    if record_video:
        video_writer.release()

if __name__ == "__main__":
    launch_trajectory_checker()
