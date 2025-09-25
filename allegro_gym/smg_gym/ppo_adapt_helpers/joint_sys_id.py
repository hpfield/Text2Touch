"""
python joint_sys_id.py task=allegro_debug test=True headless=True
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
        '../saved_control_param/sim_pd_control_sim_param_ranges',
    )
    trajectory_dir = 'joint_trajectories_1'
    initialize_with_previous = True
    optimize_finger_unique = True
    
    if not os.path.isdir(save_param_dir):
        os.mkdir(save_param_dir)

    # List of trajectories to optimize over
    hand_set_traj_list = [
        'palm_up', 
        'palm_down', 
        'base_up', 
        'base_down', 
        'thumb_up',
        'thumb_down'
        ]
    num_traj = len(hand_set_traj_list)

    # Load reference trajectory and actions
    target_joint_pos_array = []
    sampled_actions = []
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
        max_steps = len(ref_df) - 1

        target_joint_pos_array.append(ref_df['joint_pos'])
        sampled_actions.append(ref_df['actions'])

    target_joint_pos_array = to_torch(target_joint_pos_array, dtype=torch.float, device=env.device).reshape(1, num_traj*(max_steps + 1), 16)
    sampled_actions = to_torch(sampled_actions, dtype=torch.float, device=env.device)
    
    def get_actions(hand_set_id, row_counter):
        actions = sampled_actions[hand_set_id, row_counter].unsqueeze(0).repeat((env.num_envs, 1))
        return actions
    
    # optimisation param
    elite_num = math.ceil(0.1 * env.num_envs)
    mutate_num = math.ceil(0.6 * env.num_envs)
    gaussian_noise = 0.1
    best_value = -np.inf
    best_joint_pos = None
    num_iterations = 500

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
        dof_param_range = robot_dof_range[param_name]['upper'] - robot_dof_range[param_name]['lower']
        return dof_param_range
    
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
    dof_p_gains_sample = get_param_sample('p_gains')
    dof_d_gains_sample = get_param_sample('d_gains')
    dof_mass_sample = get_param_sample('mass')     
    dof_friction_sample = get_param_sample('friction')
    dof_armature_sample =  get_param_sample('armature')
    
    if initialize_with_previous:
        # Insert saved params if exist, otherwise load default
        if not is_directory_empty(save_param_dir):
            print('Loading previous saved control params into the population....')
            prev_dof_p_gains = to_torch(np.load(os.path.join(save_param_dir, 'best_p_gains.npy')), device=env.device)
            prev_dof_d_gains = to_torch(np.load(os.path.join(save_param_dir, 'best_d_gains.npy')), device=env.device)
            prev_dof_mass = to_torch(np.load(os.path.join(save_param_dir, 'best_link_masses.npy')), device=env.device)
            prev_dof_friction = to_torch(np.load(os.path.join(save_param_dir, 'best_link_friction.npy')), device=env.device)
            prev_dof_armature = to_torch(np.load(os.path.join(save_param_dir, 'best_link_armature.npy')), device=env.device)
        else:
            prev_dof_p_gains = robot_dof_gains["p_gains"]
            prev_dof_d_gains = robot_dof_gains["d_gains"]
            prev_dof_mass = to_torch(robot_dof_properties["masses"], device=env.device)
            prev_dof_friction = to_torch(robot_dof_properties["friction"], device=env.device)
            prev_dof_armature = to_torch(robot_dof_properties["armature"], device=env.device)

        dof_p_gains_sample[0, :] = get_sample_from_dof_param(prev_dof_p_gains)
        dof_d_gains_sample[0, :] = get_sample_from_dof_param(prev_dof_d_gains)
        dof_mass_sample[0, :] = get_sample_from_dof_param(prev_dof_mass)
        dof_friction_sample[0, :] = get_sample_from_dof_param(prev_dof_friction)
        dof_armature_sample[0, :] = get_sample_from_dof_param(prev_dof_armature)

    p_gains_range = get_param_ranges('p_gains')
    d_gains_range = get_param_ranges('d_gains')
    mass_range = get_param_ranges('mass')
    friction_range = get_param_ranges('friction')
    armature_range = get_param_ranges('armature')
    
    # Start EA optimisation#
    env.reset()
    for i in range(num_iterations):
        joint_pos_array = torch.zeros((env.num_envs, num_traj, max_steps + 1, 16), dtype=torch.float, device=env.device)

        dof_p_gains = get_dof_param_from_sample(dof_p_gains_sample)
        dof_d_gains = get_dof_param_from_sample(dof_d_gains_sample)
        dof_mass = get_dof_param_from_sample(dof_mass_sample)
        dof_friction = get_dof_param_from_sample(dof_friction_sample)
        dof_armature = get_dof_param_from_sample(dof_armature_sample)
        env.set_hand_properties(dof_p_gains, dof_d_gains, dof_mass, dof_friction, dof_armature)

        # iterate over list of target trajectories
        for hand_set_id, hand_set_name in enumerate(hand_set_traj_list):
            env.set_default_hand_orn(hand_config[hand_set_name])
            row_counter = 0
            joint_pos_array[:, hand_set_id, row_counter] = env.hand_joint_pos
            row_counter += 1

            for n in range(max_steps):
                actions = get_actions(hand_set_id, row_counter)
                obs_dict, r, done, info = env.step(actions)
                joint_pos_array[:, hand_set_id, row_counter] = env.hand_joint_pos
                row_counter += 1

        joint_pos_array = joint_pos_array.reshape(env.num_envs, num_traj*(max_steps + 1), 16)

        # Compute sum of the root mean square for all the joints over the trajectory
        values = -torch.sum(torch.sqrt(torch.mean((joint_pos_array - target_joint_pos_array)**2, dim=1)), dim=-1)
        topk = torch.topk(values, elite_num)
        elite_indices, elite_values = topk.indices, topk.values

        current_p_gains_sample = dof_p_gains_sample.clone()
        current_d_gains_sample =  dof_d_gains_sample.clone()
        current_mass_sample =  dof_mass_sample.clone()
        current_friction_sample =  dof_friction_sample.clone()
        current_armature_sample = dof_armature_sample.clone()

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
            best_joint_pos = best_joint_pos.reshape((num_traj, max_steps + 1, 16))
            for hand_set_id, hand_set_name in enumerate(hand_set_traj_list):
                df = pd.DataFrame(columns=['joint_pos'])
                for j in range(max_steps + 1):
                    df.loc[j] = [list(best_joint_pos[hand_set_id, j, 0:16].cpu().numpy())]

                optima_traj_file = 'isaacgym_proprio_optimised_ranges'
                csv_filename = os.path.join(
                    data_dir,
                    trajectory_dir,
                    sample_name + hand_set_name,
                    f'{optima_traj_file}.csv',
                )
                df.to_csv(csv_filename, index=False)

            print(f'Saving best trajectory {trajectory_dir}/{optima_traj_file}.csv to following folders {hand_set_traj_list}')

        print('Best root mean square at iteraton {}: {}'.format(i, -best_value))

        # Generate new samples 
        dof_p_gains_sample = get_param_sample('p_gains')
        dof_d_gains_sample = get_param_sample('d_gains')
        dof_mass_sample = get_param_sample('mass')     
        dof_friction_sample = get_param_sample('friction')
        dof_armature_sample =  get_param_sample('armature')

        # Get elite population
        elite_p_gains = current_p_gains_sample[elite_indices].clone() 
        elite_d_gains = current_d_gains_sample[elite_indices].clone() 
        elite_mass = current_mass_sample[elite_indices].clone()
        elite_friction = current_friction_sample[elite_indices].clone()
        elite_armature = current_armature_sample[elite_indices].clone()

        # Replace new samples with elites
        dof_p_gains_sample[:elite_num] = elite_p_gains
        dof_d_gains_sample[:elite_num] = elite_d_gains
        dof_mass_sample[:elite_num] = elite_mass
        dof_friction_sample[:elite_num] = elite_friction
        dof_armature_sample[:elite_num] = elite_armature

        # mutate elites and place in samples
        p_gains_rand_stddev = torch_rand_float(-1.0, 1.0, (mutate_num, optimize_param_dim), device=env.device) * p_gains_range
        d_gains_rand_stddev = torch_rand_float(-1.0, 1.0, (mutate_num, optimize_param_dim), device=env.device) * d_gains_range
        link_masses_rand_stddev = torch_rand_float(-1.0, 1.0, (mutate_num, optimize_param_dim), device=env.device) * mass_range
        link_friction_rand_stddev = torch_rand_float(-1.0, 1.0, (mutate_num, optimize_param_dim), device=env.device) * friction_range
        link_armature_rand_stddev = torch_rand_float(-1.0, 1.0, (mutate_num, optimize_param_dim), device=env.device) * armature_range

        mutate_idx = np.random.randint(elite_num, size=mutate_num)
        dof_p_gains_sample[elite_num: elite_num+mutate_num] = elite_p_gains[mutate_idx] + gaussian_noise * p_gains_rand_stddev
        dof_d_gains_sample[elite_num: elite_num+mutate_num] = elite_d_gains[mutate_idx] + gaussian_noise * d_gains_rand_stddev
        dof_mass_sample[elite_num: elite_num+mutate_num] = elite_mass[mutate_idx] + gaussian_noise * link_masses_rand_stddev
        dof_friction_sample[elite_num: elite_num+mutate_num] = elite_friction[mutate_idx] + gaussian_noise * link_friction_rand_stddev
        dof_armature_sample[elite_num: elite_num+mutate_num] = elite_armature[mutate_idx] + gaussian_noise * link_armature_rand_stddev

        # limit parametes 
        dof_p_gains_sample = saturate(dof_p_gains_sample, lower=robot_dof_range['p_gains']['lower'], upper=robot_dof_range['p_gains']['upper'])
        dof_d_gains_sample = saturate(dof_d_gains_sample, lower=robot_dof_range['d_gains']['lower'], upper=robot_dof_range['d_gains']['upper'])
        dof_mass_sample = saturate(dof_mass_sample, lower=robot_dof_range['mass']['lower'], upper=robot_dof_range['mass']['upper'])
        dof_friction_sample = saturate(dof_friction_sample, lower=robot_dof_range['friction']['lower'], upper=robot_dof_range['friction']['upper'])
        dof_armature_sample = saturate(dof_armature_sample, lower=robot_dof_range['armature']['lower'], upper=robot_dof_range['armature']['upper'])
        
    print('Best p_gains: ', best_dof_p_gains)
    print('Best d_gains: ', best_dof_d_gains)
    print('Best link masses', best_dof_mass)
    print('Best link friction', best_dof_friction)
    print('Best link armature', best_dof_armature)

    # # Run another rollout with the best control parameters
    # best_p_gains = best_p_gains.repeat((env.num_envs, 1))
    # best_d_gains = best_d_gains.repeat((env.num_envs, 1))
    # best_link_masses = best_link_masses.repeat((env.num_envs, 1))
    # best_link_friction = best_link_friction.repeat((env.num_envs, 1))
    # best_link_armature = best_link_armature.repeat((env.num_envs, 1))
    
    # env.set_hand_properties(best_p_gains, best_d_gains, best_link_masses, best_link_friction, best_link_armature)
    # env.reset_buf = torch.ones(size=(env.num_envs,), dtype=torch.long, device=env.device)
    # env.apply_resets()

    # df = pd.DataFrame(columns=['joint_pos'])
    # row_counter = 0
    # df.loc[row_counter] = [list(env.hand_joint_pos[0].cpu().numpy())]
    # row_counter += 1

    # for n in range(max_steps):
    #     actions = get_actions().repeat((env.num_envs, 1))
    #     obs_dict, r, done, info = env.step(actions)
    #     df.loc[row_counter] = [list(env.hand_joint_pos[0].cpu().numpy())]
    #     row_counter += 1

    # csv_filename = os.path.join(
    #     data_dir,
    #     'joint_trajectories',
    #     sample_name,
    #     'issacgym_proprio_optimised_test.csv',
    # )
    # print(f'Saving best data to {csv_filename}')
    # df.to_csv(csv_filename, index=False)

if __name__ == "__main__":
    launch_trajectory_checker()
