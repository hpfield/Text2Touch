import matplotlib.pyplot as plt
import random 

import numpy as np
import os, sys
import pandas as pd
import ast


def compute_rmse(simulated, real):
    return np.sqrt(np.mean((np.array(simulated) - np.array(real))**2))

def convert_string_to_arrays(string):
    parsed_list = ast.literal_eval(string)
    return [element for element in parsed_list]

root_directory = os.path.dirname(__file__)
trajectory_type =  'joint_trajectories_1'
# trajectory_type =  'trajectories'
# sample_name = 'sample_palm_up'
# sample_name = 'sample_palm_down'
# sample_name = 'sample_base_up'
# sample_name = 'sample_base_down'
# sample_name = 'sample_thumb_up'
# sample_name = 'sample_thumb_down'
# sample_name = 'sample_palm_up_rollout'
# sample_name = 'sample_palm_down_rollout'
# sample_name = 'sample_base_up_rollout'
# sample_name = 'sample_base_down_rollout'
# sample_name = 'sample_thumb_up_rollout'
sample_name = 'sample_thumb_down_rollout'
csv_file_list = [
    'sampled_action',
    'allegro_use_csv_joints',
    'isaacgym_proprio_use_csv_joints', 
    'isaacgym_proprio_optimised_thumb_down'
]

# Possible datas to plot 
# 'actions', 'joint_pos', 'joint_vel', 'joint_eff', 'fingertip_pos', 'fingertip_orn', 'latest_action', 'prev_action',
# 'target_joint_pos', "bool_tip_contacts", "net_tip_contact_forces", "net_tip_contact_force_mags", "tip_contact_pose", 
# "object_pos", "object_orn"
data_column_to_plot = "joint_pos"
# data_column_to_plot = 'net_tip_contact_force_mags'

# Assuming each row in 'joint_pos' is a list of 16 elements
num_rows = 4
num_columns = 4
num_plots = num_rows * num_columns

# colour = ['r', 'r', 'b', 'b', 'g', 'g', 'k', 'k']
# colour = ['r', 'b', 'g', 'k']

# Creating subplots
fig, axs = plt.subplots(num_rows, num_columns, figsize=(15, 10))  # Adjust layout and size as needed
axs = axs.flatten()  # Flatten the array to easily iterate over it

for csv_file in csv_file_list:
    data_directory = os.path.join(root_directory, trajectory_type, sample_name, csv_file + '.csv')
    df = pd.read_csv(data_directory)
    df[data_column_to_plot] = df[data_column_to_plot].apply(convert_string_to_arrays)
    
    for i in range(num_plots):
        # Extracting the ith element from each row in 'joint_pos'
        data_to_plot = df[data_column_to_plot].apply(lambda x: x[i])
        # data_to_plot = data_to_plot[:50]

        # Plotting on the ith subplot
        axs[i].plot(data_to_plot[0:600], label=csv_file)
        # axs[i].plot(data_to_plot[:300], label=csv_file, color=colour[i])        # for plotting different colours fingers
        # axs[i].set_title(data_column_to_plot + f' {i+1}')

        # axs[i].set_xlim([0, 300])

        # axs[i].set_ylim([-35, 35])
        # axs[i].set_ylim([0, 2])

# Adding legend to the last subplot
axs[-1].legend()

# ax.set_xlim([-30, 30])/

plt.tight_layout()

save_image_path = os.path.join(root_directory, trajectory_type, sample_name, f'{data_column_to_plot}.png')
plt.savefig(save_image_path)

plt.show()
