import matplotlib.pyplot as plt
import random 

import numpy as np
import os, sys
import pandas as pd
import ast

def compute_rmse(simulated, real):
    return np.sum(np.sqrt(np.mean((simulated - real)**2, axis=0)))

def convert_string_to_arrays(string):
    parsed_list = ast.literal_eval(string)
    return [element for element in parsed_list]

root_directory = os.path.dirname(__file__)
trajectory_type =  'joint_trajectories_1'
data_column= "joint_pos"

sample_names = [
    'sample_palm_up', 
    'sample_palm_down', 
    'sample_base_up', 
    'sample_base_down', 
    'sample_thumb_up', 
    'sample_thumb_down'
    ]

# Files 
real_file = 'allegro_use_csv_joints'
sim_file = [
    'isaacgym_proprio_use_csv_joints', 
    'isaacgym_proprio_optimised', 
    'isaacgym_proprio_optimised_cma', 
    'isaacgym_proprio_optimised_cma_1',
    'isaacgym_proprio_optimised_cma_2',
    'isaacgym_proprio_optimised_cma_3'
    ]

# Initialize 
# total_avg_error = {}
all_joint_pos = {}
for csv_file in sim_file:
    # total_avg_error[csv_file] = 0
    all_joint_pos[csv_file] = []

all_ref_joint_pos = []
for sample_name in sample_names:

    # Get reference data
    ref_data_directory = os.path.join(root_directory, trajectory_type, sample_name, real_file + '.csv')
    ref_df = pd.read_csv(ref_data_directory)
    ref_df[data_column] = ref_df[data_column].apply(convert_string_to_arrays)
    ref_joint_pos = np.array(ref_df[data_column].apply(lambda x: np.array(x)).tolist())
    all_ref_joint_pos.append(ref_joint_pos)

    for csv_file in sim_file:
        data_directory = os.path.join(root_directory, trajectory_type, sample_name, csv_file + '.csv')
        df = pd.read_csv(data_directory)
        df[data_column] = df[data_column].apply(convert_string_to_arrays)
        joint_pos = np.array(df[data_column].apply(lambda x: np.array(x)).tolist())

        # Compute rmse
        error = compute_rmse(joint_pos, ref_joint_pos)
        # print(f'Joint error for {sample_name} {csv_file} is {error}')

        # sum total error over all samples
        all_joint_pos[csv_file].append(joint_pos)
        # total_avg_error[csv_file] += error

# Compute total average error 
all_ref_joint_pos = np.stack(all_ref_joint_pos)
num_traj, max_steps, num_joints = all_ref_joint_pos.shape
all_ref_joint_pos = all_ref_joint_pos.reshape(num_traj*(max_steps), num_joints)
for csv_file in sim_file:
    all_joint_pos[csv_file] = np.stack(all_joint_pos[csv_file]).reshape(num_traj*(max_steps), num_joints)
    avg_error = compute_rmse(all_joint_pos[csv_file], all_ref_joint_pos)
    print(f'Total average joint error for {csv_file} is {avg_error}')

