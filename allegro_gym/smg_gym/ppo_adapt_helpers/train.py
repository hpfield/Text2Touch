# --------------------------------------------------------
# In-Hand Object Rotation via Rapid Motor Adaptation
# https://arxiv.org/abs/2210.04887
# Copyright (c) 2022 Haozhi Qi
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Based on: IsaacGymEnvs
# Copyright (c) 2018-2022, NVIDIA Corporation
# Licence under BSD 3-Clause License
# https://github.com/NVIDIA-Omniverse/IsaacGymEnvs/
# --------------------------------------------------------

import isaacgym
import time
import os
import hydra
import datetime
from pathlib import Path
from termcolor import cprint
from omegaconf import DictConfig, OmegaConf
from hydra.utils import to_absolute_path
import sys

from smg_gym.utils.ppo_adapt_utils.ppo.ppo import PPO
from smg_gym.utils.ppo_adapt_utils.padapt.padapt import ProprioAdapt
from smg_gym.tasks import task_map 

from isaacgymenvs.utils.reformat import omegaconf_to_dict, print_dict
from isaacgymenvs.utils.utils import set_np_formatting, set_seed


class Tee:
    def __init__(self, *files):
        self.files = files
    def write(self, data):
        for f in self.files:
            f.write(data)
    def flush(self):
        for f in self.files:
            f.flush()

@hydra.main(config_name='config', config_path='./cfg')
def main(config: DictConfig):
    start_time = time.time()
    exp_date = config.task.env.env_name + '_{date:%y-%m-%d-%H-%M-%S}'.format(date=datetime.datetime.now())
    experiment_dir = os.path.join('runs', exp_date)
    output_dir = Path.cwd() / experiment_dir
    os.makedirs(output_dir, exist_ok=True)
    log_file = open(output_dir / 'experiment.log', 'w')
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    print('Starting')

    if config.checkpoint:
        config.checkpoint = to_absolute_path(config.checkpoint)
        # print(f'Checkpoint: {config.checkpoint}')
    
        # Get config file saved in checkpoint
        config_name = os.path.join(Path(config.checkpoint).parent.parent, 'config.yaml')
        config_old = OmegaConf.load(
            config_name
        )
        config.task.enabled_obs = config_old.task.enabled_obs
        config.task.enabled_states = config_old.task.enabled_states
        config.task.enabled_priv_obs = config_old.task.enabled_priv_obs
        config.task.enabled_history_obs = config_old.task.enabled_history_obs
    cfg_dict = omegaconf_to_dict(config)
    # print_dict(cfg_dict)

    # set numpy formatting for printing only
    set_np_formatting()

    # sets seed. if seed is -1 will pick a random one
    config.seed = set_seed(config.seed)

    # if there is no config or if it's stage 1 training, then save config
    saved_config_path = os.path.join(output_dir, 'config.yaml')
    if not os.path.exists(saved_config_path) or config.train.algo == 'PPO':
        with open(saved_config_path, 'w') as f:
            f.write(OmegaConf.to_yaml(config))

    saved_config_path = output_dir / 'config.yaml'
    if not saved_config_path.exists() or config.train.algo == 'PPO':
        with open(saved_config_path, 'w') as f:
            f.write(OmegaConf.to_yaml(config))  

    cprint('Start Building the Environment', 'green', attrs=['bold'])
    
    env = task_map[config.task_name](
        cfg=omegaconf_to_dict(config.task),
        sim_device=config.sim_device,
        graphics_device_id=config.graphics_device_id,
        headless=config.headless,
    )

    # output_dif = os.path.join('runs', config.train.ppo.output_name)
    # os.makedirs(output_dif, exist_ok=True)
    
    print("Network Directory:", Path.cwd() / experiment_dir / "stage1_nn")
    print("Tensorboard Directory:", Path.cwd() / experiment_dir / "stage1_tb")
    
  
    algo = config.train.algo
    if algo == "PPO":
        agent = PPO(env, output_dir, full_config=config)
    elif algo == "ProprioAdapt":
        agent = ProprioAdapt(env, output_dir, full_config=config)
    
    if config.test:
        agent.restore_test(config.train.load_path)
        agent.test()
    else:
        # check whether execute train on ppo_adapt by mistake:
        if config.train.algo == 'PPO':
            if not config.train.ppo.proprio_adapt:
                stage = 'stage1_nn'
            else:
                stage = config.train.ppo.trainable_modules + '_' + 'stage3_nn'
        else:
            stage =  config.train.ppo.trainable_modules + '_' + 'stage2_nn'
            
        best_ckpt_path = os.path.join(
            experiment_dir,
            stage, 'best.pth'
        )
        if os.path.exists(best_ckpt_path):
            user_input = input(
                f'are you intentionally going to overwrite files in {experiment_dir}, type yes to continue \n')
            if user_input != 'yes':
                exit()

        agent.restore_train(config.train.load_path)
        agent.train()

        end_time = time.time()

        # Calculate the total time taken
        total_time = end_time - start_time

        # Convert the total time to days, hours, minutes, and seconds
        days = total_time // (24 * 3600)
        total_time %= (24 * 3600)
        hours = total_time // 3600
        total_time %= 3600
        minutes = total_time // 60
        seconds = total_time % 60
        print(f"Time taken: {int(days)} days, {int(hours)} hours, {int(minutes)} minutes, {seconds:.2f} seconds")



if __name__ == '__main__':
    main()
