"""
python joint_optimize.py task=allegro_debug test=True headless=True
"""

# need to import isaacgym before torch
import isaacgym

import pandas as pd
from pathlib import Path
from ast import literal_eval
import math
import numpy as np
import os
import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from hydra.utils import to_absolute_path
from termcolor import cprint
import cma

from ipdb import set_trace

from isaacgymenvs.utils.reformat import omegaconf_to_dict, print_dict
from isaacgymenvs.utils.utils import set_seed, set_np_formatting
from isaacgym.torch_utils import to_torch, torch_rand_float

from smg_gym.utils.torch_jit_utils import saturate
from smg_gym.utils.general_utils import is_directory_empty
from smg_gym.utils.ppo_adapt_utils.ppo.ppo import PPO
from smg_gym.utils.ppo_adapt_utils.padapt.padapt import ProprioAdapt
from smg_gym.tasks import task_map 

from smg_gym.tasks.allegro_object_task_params import AllegroObjectTaskDimensions
from smg_gym.ppo_adapt_helpers.gaiting_param import hand_config
from smg_gym.ppo_adapt_helpers.gaiting_param import init_joint_pos
from smg_gym.tasks.allegro_object_task_params import robot_dof_gains
from smg_gym.tasks.allegro_object_task_params import robot_dof_properties
from smg_gym.tasks.allegro_object_task_params import robot_dof_range

@hydra.main(config_name="config", config_path="./cfg")
def launch_trajectory_checker(config: DictConfig):

    # Edit task setup 
    config.task.env.num_envs = 8192
    config.task.asymmetric_obs = True

    action_type = "use_csv_joints"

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

    env._robot_limits["joint_pos"].default = torch.tensor(init_joint_pos, dtype=torch.float, device=env.device)
    simple_run_env(env, config)

def simple_run_env(env, config):

    data_dir = '/home/max-yang/Documents/Projects/allegro/smg_gym/smg_gym/ppo_adapt_helpers/analysis'
    # data_dir = '/home/qt21590/Documents/Projects/isaac_gym/smg_gym/smg_gym/ppo_adapt_helpers/analysis'
    sample_name = 'sample_'
    save_param_dir = os.path.join(
        os.path.dirname(__file__),
        '../saved_control_param/sim_param_thumb_down',
    )
    trajectory_dir = 'joint_trajectories_1'
    optimize_finger_unique = True
    
    if not os.path.isdir(save_param_dir):
        os.mkdir(save_param_dir)

    # List of trajectories to optimize over
    hand_set_traj_list = [
        # 'palm_up', 
        # 'palm_down', 
        # 'base_up', 
        # 'base_down', 
        # 'thumb_up',
        'thumb_down',
        # 'palm_up_rollout', 
        # 'palm_down_rollout', 
        # 'base_up_rollout', 
        # 'base_down_rollout', 
        # 'thumb_up_rollout',
        'thumb_down_rollout'
        ]
    num_traj = len(hand_set_traj_list)

    # Load reference trajectory and actions
    max_steps_array = []
    total_steps = 0
    target_joints_array = torch.zeros((0, 16), dtype=torch.float, device=env.device)
    sampled_actions_array = torch.zeros((0, 16), dtype=torch.float, device=env.device)

    for i in range(num_traj):
        ref_df_name = os.path.join(
            data_dir,
            trajectory_dir,
            sample_name + hand_set_traj_list[i],
            'allegro_use_csv_joints.csv'
        )
        ref_df = pd.read_csv(ref_df_name)
        ref_df['actions'] = ref_df['actions'].apply(lambda x: literal_eval(x))
        ref_df['joint_pos'] = ref_df['joint_pos'].apply(lambda x: literal_eval(x))
        max_steps_array.append(len(ref_df) - 1)
        total_steps += len(ref_df)
        
        target_joints_array = torch.cat([target_joints_array, to_torch(ref_df['joint_pos'], dtype=torch.float, device=env.device)], dim=0)
        sampled_actions_array = torch.cat([sampled_actions_array, to_torch(ref_df['actions'], dtype=torch.float, device=env.device)], dim=0)

    def get_actions(current_step):
        actions = sampled_actions_array[current_step].unsqueeze(0).repeat((env.num_envs, 1))
        return actions
    
    # optimisation param
    best_value = -np.inf
    best_joint_pos = None

    if optimize_finger_unique:
        optimize_param_dim = AllegroObjectTaskDimensions.NumUniqueJoint.value
    else:
        optimize_param_dim = AllegroObjectTaskDimensions.ActionDim.value

    # In the following we only opimtizing 2 unique fingers since index middle and pinky are the same
    def get_param_sample(param_name):
        '''
        Get sample param from lower and upper ranges,
        '''
        dof_param_sample = to_torch(np.random.uniform(
            robot_dof_range[param_name]['lower'].cpu().numpy(), 
            robot_dof_range[param_name]['upper'].cpu().numpy(), 
            size=(env.num_envs, optimize_param_dim)), 
            dtype=torch.float, device=env.device)
        return dof_param_sample
    
    def get_param_ranges(param_name):
        '''
        Get sample param ranges
        '''
        return robot_dof_range[param_name]['lower'], robot_dof_range[param_name]['upper']
    
    def get_dof_param_from_sample(param_sample):
        '''
        Get the dof param for each finger (8) given samples for unique fingers (16)
        '''
        if optimize_finger_unique:
            dof_param = torch.cat([param_sample.clone(), param_sample[:, :4].clone(), param_sample[:, :4].clone()], dim=1)
        else:
            dof_param = param_sample.clone()
        return dof_param

    def get_sample_from_dof_param(dof_param):
        '''
        Get the samples for unique fingers (8) given dof params for each finger (16)
        '''
        if optimize_finger_unique:
            param_sample = dof_param[0:8].clone()
        else:
            param_sample = dof_param.clone()
        return param_sample
    
    # convert dof param ranges to tensor 
    for param_name in robot_dof_range.keys():
        robot_dof_range[param_name]['lower'] = torch.tensor(robot_dof_range[param_name]['lower'] , dtype=torch.float, device=env.device)
        robot_dof_range[param_name]['upper'] = torch.tensor(robot_dof_range[param_name]['upper'] , dtype=torch.float, device=env.device)

    # Set initial guess for p gains and d gains    
    init_dof_p_gains = get_sample_from_dof_param(robot_dof_gains["p_gains"])
    init_dof_d_gains = get_sample_from_dof_param(robot_dof_gains["d_gains"])
    init_dof_mass = get_sample_from_dof_param(to_torch(robot_dof_properties["masses"], device=env.device))
    init_dof_friction = get_sample_from_dof_param(to_torch(robot_dof_properties["friction"], device=env.device))
    init_dof_armature = get_sample_from_dof_param(to_torch(robot_dof_properties["armature"], device=env.device))
   
    p_gains_low, p_gains_high = get_param_ranges('p_gains')
    d_gains_low, d_gains_high = get_param_ranges('d_gains')
    mass_low, mass_high = get_param_ranges('mass')
    friction_low, friction_high = get_param_ranges('friction')
    armature_low, armature_high = get_param_ranges('armature')

    p_gains_sigma = (p_gains_high - p_gains_low) * 0.1
    d_gains_sigma = (d_gains_high - d_gains_low) * 0.1
    mass_sigma = (mass_high - mass_low) * 0.1
    friction_sigma = (friction_high - friction_low) * 0.1
    armature_sigma = (armature_high - armature_low) * 0.1
    
    # Set up cma-es
    x0 = torch.concat([init_dof_p_gains, init_dof_d_gains, init_dof_mass, init_dof_friction, init_dof_armature], dim=0)
    sigma_scaling = torch.concat([p_gains_sigma, d_gains_sigma, mass_sigma, friction_sigma, armature_sigma], dim=0)
    bounds_low = torch.concat([p_gains_low, d_gains_low, mass_low, friction_low, armature_low], dim=0)
    bounds_high = torch.concat([p_gains_high, d_gains_high, mass_high, friction_high, armature_high], dim=0)

    opts = {
        "scaling_of_variables": sigma_scaling.cpu().numpy(), 
        "popsize": env.num_envs,
        "bounds": [bounds_low.cpu().numpy(), bounds_high.cpu().numpy()],
        "tolfun": 1e-5,
        "tolfunhist": 1e-6,
        }
    es = cma.CMAEvolutionStrategy(
        x0=x0.cpu().numpy(),
        sigma0=1.0,
        inopts=opts,
    )

    # Start EA optimisation #
    itr = 0
    env.reset()
    while not es.stop():
        joint_pos_array = torch.zeros((env.num_envs, total_steps, 16), dtype=torch.float, device=env.device)

        # generate samples
        xs = es.ask()
        samples = to_torch(xs, device=env.device)
        dof_p_gains_sample = samples[:, 0: optimize_param_dim]
        dof_d_gains_sample = samples[:, optimize_param_dim: optimize_param_dim*2]
        dof_mass_sample = samples[:, optimize_param_dim*2: optimize_param_dim*3]
        dof_friction_sample = samples[:, optimize_param_dim*3: optimize_param_dim*4]
        dof_armature_sample = samples[:, optimize_param_dim*4: optimize_param_dim*5]

        dof_p_gains = get_dof_param_from_sample(dof_p_gains_sample)
        dof_d_gains = get_dof_param_from_sample(dof_d_gains_sample)
        dof_mass = get_dof_param_from_sample(dof_mass_sample)
        dof_friction = get_dof_param_from_sample(dof_friction_sample)
        dof_armature = get_dof_param_from_sample(dof_armature_sample)
        env.set_hand_properties(dof_p_gains, dof_d_gains, dof_mass, dof_friction, dof_armature)

        # iterate over list of target trajectories
        current_step = 0
        for hand_set_id, hand_set_name in enumerate(hand_set_traj_list):
            env.set_default_hand_orn(hand_config[hand_set_name])
            joint_pos_array[:, current_step] = env.hand_joint_pos
            current_step += 1

            for n in range(max_steps_array[hand_set_id]):
                actions = get_actions(current_step)
                obs_dict, r, done, info = env.step(actions)
                joint_pos_array[:, current_step] = env.hand_joint_pos
                current_step += 1
        
        # Compute sum of the root mean square for all the joints over the trajectory
        values_to_maximize = -torch.sum(torch.sqrt(torch.mean((joint_pos_array - target_joints_array)**2, dim=1)), dim=-1)
        values_to_minimize = -values_to_maximize.clone().cpu().numpy()

        topk = torch.topk(values_to_maximize, 1)
        elite_indices, elite_values = topk.indices, topk.values

        # update cma-es
        es.tell(xs, values_to_minimize)
        es.disp()

        # Save best data
        if elite_values[0] > best_value:
            best_value = elite_values[0]
            best_joint_pos = joint_pos_array[elite_indices[0], :]
            best_dof_p_gains = dof_p_gains[elite_indices[0]]
            best_dof_d_gains = dof_d_gains[elite_indices[0]]
            best_dof_mass = dof_mass[elite_indices[0]]
            best_dof_friction = dof_friction[elite_indices[0]]
            best_dof_armature = dof_armature[elite_indices[0]]

            np.save(os.path.join(save_param_dir, 'best_p_gains.npy'), best_dof_p_gains.cpu().numpy())
            np.save(os.path.join(save_param_dir, 'best_d_gains.npy'), best_dof_d_gains.cpu().numpy())
            np.save(os.path.join(save_param_dir, 'best_link_masses.npy'), best_dof_mass.cpu().numpy())
            np.save(os.path.join(save_param_dir, 'best_link_friction.npy'), best_dof_friction.cpu().numpy())
            np.save(os.path.join(save_param_dir, 'best_link_armature.npy'), best_dof_armature.cpu().numpy())
            print(f'Saving best param to {save_param_dir}')

            # Save the optimised joint trajectory   
            save_step = 0
            for hand_set_id, hand_set_name in enumerate(hand_set_traj_list):
                df = pd.DataFrame(columns=['joint_pos'])
                for j in range(max_steps_array[hand_set_id] + 1):
                    df.loc[j] = [list(best_joint_pos[j + save_step, 0:16].cpu().numpy())]
                save_step += max_steps_array[hand_set_id] + 1

                optima_traj_file = 'isaacgym_proprio_optimised_thumb_down'
                csv_filename = os.path.join(
                    data_dir,
                    trajectory_dir,
                    sample_name + hand_set_name,
                    f'{optima_traj_file}.csv',
                )
                df.to_csv(csv_filename, index=False)

            print(f'Saving best trajectory {trajectory_dir}/{optima_traj_file}.csv to following folders {hand_set_traj_list}')

        print('Best root mean square at iteraton {}: {}'.format(itr, -best_value))
        itr += 1

    print('Best p_gains: ', best_dof_p_gains)
    print('Best d_gains: ', best_dof_d_gains)
    print('Best link masses', best_dof_mass)
    print('Best link friction', best_dof_friction)
    print('Best link armature', best_dof_armature)

if __name__ == "__main__":
    launch_trajectory_checker()
