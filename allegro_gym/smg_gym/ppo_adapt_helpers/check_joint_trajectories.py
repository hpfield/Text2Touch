"""
python check_joint_trajectories.py task=allegro_debug test=True headless=False
"""

# need to import isaacgym before torch
import isaacgym

import pandas as pd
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
from smg_gym.ppo_adapt_helpers.gaiting_param import init_joint_pos
from smg_gym.ppo_adapt_helpers.gaiting_param import hand_config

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

    # Edit task setup 
    config.task.env.num_envs = 1
    config.task.asymmetric_obs = True
    config.task.env.use_cached_control_param = False
    config.task.env.control_param_path = "sim_pd_control_sim_param_thumb"

    # For action sampling
    # action_type = "random"
    # action_type = "none"
    # action_type = "cosine"
    
    # For system identification
    # action_type = "use_csv_actions"
    action_type = "use_csv_joints"

    # For hand orn
    hand_orn_setting = 'palm_up' 
    # hand_orn_setting = 'palm_down'
    # hand_orn_setting = 'thumb_up' 
    # hand_orn_setting = 'thumb_down'
    # hand_orn_setting = 'base_up'
    # hand_orn_setting = 'base_down'
    default_hand_orn = hand_config[hand_orn_setting]

    if action_type == 'use_csv_joints':
        config.task.env.command_mode = 'target_position'
        # config.task.env.use_sim_pd_control = False
        config.task.env.clip_actions = 1000    # TODO: hardcoded non clipping

    cfg_dict = omegaconf_to_dict(config)
    print_dict(cfg_dict)

    # set numpy formatting for printing only
    set_np_formatting()

    # sets seed. if seed is -1 will pick a random one
    config.seed = set_seed(config.seed, torch_deterministic=config.torch_deterministic)

    cprint('Start Building the Environment', 'green', attrs=['bold'])
    env = task_map[config.task_name](
        cfg=omegaconf_to_dict(config.task),
        sim_device=config.sim_device,
        graphics_device_id=config.graphics_device_id,
        headless=config.headless,
    )

    # Set env variiables
    env._robot_limits["joint_pos"].default = torch.tensor(init_joint_pos, dtype=torch.float, device=env.device)
    env.set_default_hand_orn(default_hand_orn)
    # env._robot_dof_properties["max_position_delta_rad"] = np.deg2rad(2.0) 
    # env.actions_scale = np.deg2rad(2.0)

    output_dif = os.path.join('runs', config.train.ppo.output_name)
    os.makedirs(output_dif, exist_ok=True)

    agent = eval(config.train.algo)(env, output_dif, full_config=config)
    if action_type not in ['use_csv_actions', 'use_csv_joints', 'static', 'random', 'cosine']:
        if config.checkpoint:
            cprint(f'Loading checkpoint from {config.checkpoint}', 'green', attrs=['bold'])
            agent.restore_test(config.train.load_path)
        else:
            raise ValueError('No checkpoint specified for testing with policy mode.')

    simple_run_agent(agent, hand_orn_setting, action_type=action_type)

def simple_run_agent(agent, hand_orn_setting, action_type='random'):

    data_dir = '/home/max-yang/Documents/Projects/allegro/smg_gym/smg_gym/ppo_adapt_helpers/analysis'
    # data_dir = '/home/qt21590/Documents/Projects/isaac_gym/smg_gym/smg_gym/ppo_adapt_helpers/analysis'
    trajectory_dir = 'joint_trajectories_2'
    sample_name = 'sample_' + hand_orn_setting
    joint_traj_name = 'isaacgym_proprio_{}.csv'.format(action_type)
    # joint_traj_name = 'sampled_action.csv'

    save_dir = os.path.join(data_dir, trajectory_dir, sample_name)
    if not os.path.isdir(save_dir):
        os.makedirs(save_dir)
    
    def add_to_csv(obses, actions, row_counter):
        df.loc[row_counter] = [
            list(actions[0, :].cpu().numpy()),                      # clipped action from controller (16)
            list(obses[0, 0:16].cpu().numpy()),                     # joint pos (16)
            list(obses[0, 16:32].cpu().numpy()),                    # joint vel (16)
            list(obses[0, 32:48].cpu().numpy()),                    # joint eff (16)
            list(obses[0, 48:60].cpu().numpy()),                    # fingertip pos (12)
            list(obses[0, 60:76].cpu().numpy()),                    # fingertip orn (16)
            list(obses[0, 76:92].cpu().numpy()),                    # latest action (16)
            list(obses[0, 92:108].cpu().numpy()),                   # prev action (16)
            list(obses[0, 108:124].cpu().numpy()),                  # target joint pos (16)
        ]

    if action_type == 'use_csv_actions' or  action_type == 'use_csv_joints':
        # Use sample action to collect simulation joint trajectories
        ref_df_name = os.path.join(
            data_dir,
            trajectory_dir,
            sample_name,
            'sampled_action.csv'
        )
        # Create sample action from simulation rollout
        # ref_df_name = os.path.join(
        #     data_dir,
        #     'trajectories',
        #     'trajectory_sample',
        #     'sim_rollout.csv'
        # )
        ref_df = pd.read_csv(ref_df_name)
        ref_df['actions'] = ref_df['actions'].apply(lambda x: literal_eval(x))
        ref_df['joint_pos'] = ref_df['joint_pos'].apply(lambda x: literal_eval(x))
        max_steps = len(ref_df) - 1
    else:
        max_steps = 100

    df = pd.DataFrame(
         columns=['actions', 'joint_pos', 'joint_vel', 'joint_eff', 'fingertip_pos', 'fingertip_orn', 
                  'latest_action', 'prev_action', 'target_joint_pos']
    )
    row_counter = 0

    def get_actions(step):
        if action_type == 'use_csv_actions':
            actions = to_torch(ref_df.loc[row_counter]['actions'], dtype=torch.float, device=agent.device).unsqueeze(0).repeat(agent.env.num_envs, 1)
        elif action_type == 'use_csv_joints':
            actions = to_torch(ref_df.loc[row_counter]['joint_pos'], dtype=torch.float, device=agent.device).unsqueeze(0).repeat(agent.env.num_envs, 1)
        elif action_type == 'random':
            actions = agent.env.sample_actions() # Random actions
        elif action_type == 'static':
            actions = agent.env.zero_actions() 
            # actions[0:4] = 1.0
        elif action_type == 'cosine':
            period = 25
            omega = 2*torch.pi/period
            phase_shift = period/2
            action_finger = torch.cos(torch.ones([1, 4], dtype=torch.float32, device=agent.device) * omega * step) 
            action_thumb = torch.cos(torch.ones([1, 4], dtype=torch.float32, device=agent.device) * omega * (step - phase_shift)) 
            actions = torch.cat([action_finger,  action_thumb, action_finger, action_finger], dim=-1)
            # set_trace()
        else:
            raise ValueError(f'Action type {action_type} is not recognised.')
        return actions

    # reset environment 
    agent.set_eval()
    obs_dict = agent.env.reset()

    # Add initial states
    states = obs_dict['states']
    actions = get_actions(0)
    add_to_csv(states, actions, row_counter)
    row_counter += 1

    print('hand_joint outside at env 0, ', agent.env.hand_joint_pos[0])
    # print(states[0][0:16])

    for n in range(max_steps):

        actions = get_actions(n)
        # print(actions)
        obs_dict, r, done, info = agent.env.step(actions)
        obs = obs_dict['obs']
        states = obs_dict['states']
        # set_trace()
        
        add_to_csv(states, actions, row_counter)
        row_counter += 1

    print('Max steps reached.')

    # save data
    csv_filename = os.path.join(
        data_dir,
        trajectory_dir,
        sample_name,
        joint_traj_name
    )
    print(f'Saving Data to {csv_filename}')
    df.to_csv(csv_filename, index=False)


if __name__ == "__main__":
    launch_trajectory_checker()
