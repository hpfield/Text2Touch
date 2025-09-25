# --------------------------------------------------------
# In-Hand Object Rotation via Rapid Motor Adaptation
# https://arxiv.org/abs/2210.04887
# Copyright (c) 2022 Haozhi Qi
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------

import os
import time
import torch
import numpy as np
from termcolor import cprint

from smg_gym.utils.ppo_adapt_utils.misc import AverageScalarMeter, tprint, LinearBetaSchedule
from smg_gym.utils.ppo_adapt_utils.ppo.experience import Storage
from smg_gym.utils.ppo_adapt_utils.models.models import ActorCritic
from smg_gym.utils.ppo_adapt_utils.models.running_mean_std import RunningMeanStd
from tensorboardX import SummaryWriter


class ProprioAdapt(object):
    def __init__(self, env, output_dir, full_config):
        self.device = full_config['rl_device']
        self.network_config = full_config.train.network
        self.ppo_config = full_config.train.ppo
        # ---- build environment ----
        self.env = env
        self.num_actors = self.ppo_config['num_actors']
        #! History Obs
        self.use_proprio_hist_teacher = self.ppo_config['use_proprio_hist_teacher']
        print('\n\nIn ProprioAdapt: ', self.use_proprio_hist_teacher, '\n\n')
        #!
        self.observation_space = self.env.observation_space
        self.state_space = self.env.state_space
        self.obs_shape = self.observation_space.shape
        self.state_shape = self.state_space.shape
        self.action_space = self.env.action_space
        self.actions_num = self.action_space.shape[0]
        # ---- Priv Info ----
        self.priv_info = self.ppo_config['priv_info']
        self.priv_info_dim = self.env.num_priv_obs
        self.priv_info_embed_dim = self.ppo_config['priv_info_embed_dim']
        self.proprio_adapt = self.ppo_config['proprio_adapt']
        self.trainable_modules = self.ppo_config['trainable_modules']
        self.proprio_hist_dim = self.env.history_obs_size
        self.rnn_params = self.network_config.get('rnn', None)
        self.is_rnn = True if self.rnn_params else False
        # ---- Model ----
        net_config = {
            'actor_units': self.network_config.mlp.units,
            'priv_mlp_units': self.network_config.priv_mlp.units,
            'actions_num': self.actions_num,
            'obs_input_shape': self.obs_shape,
            'state_input_shape': self.state_shape,
            'priv_info': self.priv_info,
            'proprio_adapt': self.proprio_adapt,
            'priv_info_dim': self.priv_info_dim,
            'priv_info_embed_dim': self.priv_info_embed_dim,
            'proprio_hist_dim': self.proprio_hist_dim,
            'trainable_modules': self.trainable_modules,
            'rnn_params': self.rnn_params,
            'num_seqs': self.num_actors,
            'use_proprio_hist_teacher': self.use_proprio_hist_teacher,
        }
        self.model = ActorCritic(net_config)
        self.model.to(self.device)
        self.model.eval()
        print('Actor Critic Model: ', self.model)
        self.running_mean_std = RunningMeanStd(self.obs_shape).to(self.device)
        self.running_mean_std.eval()
        self.sa_mean_std = RunningMeanStd(self.proprio_hist_dim).to(self.device)
        self.sa_mean_std.train()
        # ---- Output Dir ----
        self.output_dir = output_dir
        self.nn_dir = os.path.join(self.output_dir, self.trainable_modules + '_' + 'stage2_nn')
        self.tb_dir = os.path.join(self.output_dir, self.trainable_modules + '_' + 'stage2_tb')
        os.makedirs(self.nn_dir, exist_ok=True)
        os.makedirs(self.tb_dir, exist_ok=True)
        writer = SummaryWriter(self.tb_dir)
        self.writer = writer
        self.direct_info = {}
        # ---- Misc ----
        self.horizon_length = self.ppo_config['horizon_length']
        self.minibatch_size = self.ppo_config['minibatch_size']
        self.mini_epochs_num = self.ppo_config['mini_epochs']
        self.max_agent_steps = self.ppo_config['max_agent_steps']
        if not full_config.test:
            print('Training for {} steps'.format(self.max_agent_steps))
        self.batch_size = self.num_actors
        self.num_minibatches = self.batch_size // self.minibatch_size
        # assert self.batch_size % self.minibatch_size == 0 or full_config.test
        self.storage = Storage(self.num_actors, self.horizon_length, self.obs_shape, self.state_shape, (self.priv_info_dim, ), self.proprio_hist_dim,
                               self.action_space.shape, (self.priv_info_embed_dim, ), self.device)
        self.mean_eps_reward = AverageScalarMeter(window_size=20000)
        self.mean_eps_length = AverageScalarMeter(window_size=20000)
        self.best_rewards = -10000
        self.agent_steps = 0
        self.beta_schedular = LinearBetaSchedule(self.max_agent_steps * 0.25)
        # ---- Optim ----
        if self.trainable_modules == 'prioprio_adapt':
            trainable_module_names = ['student_encoder']
        elif self.trainable_modules == 'student_policy':
            trainable_module_names = ['student_encoder', 'actor_policy_student']
        elif self.trainable_modules == 'prioprio_adapt_policy':
            trainable_module_names = ['student_encoder', 'actor_policy_student']
        else:
            raise ValueError('Unknown trainable modules {}!'.format(self.trainable_modules))
        self.trainable_params = []
        self.trainable_param_names = []
        for name, p in self.model.named_parameters():
            if any([s in name for s in trainable_module_names]):
                self.trainable_params.append(p)
                self.trainable_param_names.append(name)
            else:
                p.requires_grad = False
        self.optim = torch.optim.Adam(self.trainable_params, lr=3e-4)
        if not full_config.test:
            print('Training following layers: ', self.trainable_param_names)
        # ---- Training Misc
        self.internal_counter = 0
        self.latent_loss_stat = 0
        self.loss_stat_cnt = 0
        batch_size = self.num_actors
        self.step_reward = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        self.step_length = torch.zeros(batch_size, dtype=torch.float32, device=self.device)

    def set_eval(self):
        self.model.eval()
        self.running_mean_std.eval()
        # self.state_mean_std.eval()
        self.sa_mean_std.eval()

    def set_train(self):
        self.model.train()
        self.running_mean_std.train()
        # self.state_mean_std.train()
        self.sa_mean_std.train()

    def get_action(self, obs_dict):
        input_dict = {
            'obs': self.running_mean_std(obs_dict['obs']).detach(),
            'proprio_hist': self.sa_mean_std(obs_dict['history_obs'].detach()),
        }
        # else:
        #     input_dict = {
        #         'states': self.state_mean_std(obs_dict['states'].detach()),
        #         'priv_info': obs_dict['priv_obs'],
        #     }
        mu, states = self.model.act_inference(input_dict)
        return mu, states

    def test(self):
        self.set_eval()
        obs_dict = self.env.reset()
        while True:                       
            mu, _ = self.get_action(obs_dict)
            mu = torch.clamp(mu, -1.0, 1.0)
            obs_dict, r, done, info = self.env.step(mu)

    def train(self):
        _t = time.time()
        _last_t = time.time()

        obs_dict = self.env.reset()
        self.agent_steps += self.batch_size
        while self.agent_steps <= self.max_agent_steps:
            input_dict = {
                'obs': self.running_mean_std(obs_dict['obs']).detach(),
                'priv_info': obs_dict['priv_obs'],
                'proprio_hist': self.sa_mean_std(obs_dict['history_obs'].detach()),
            }
            # else:
            #     input_dict = {
            #         'obs': self.running_mean_std(obs_dict['obs']).detach(),
            #         'states': self.state_mean_std(obs_dict['states'].detach()),
            #         'priv_info': obs_dict['priv_obs'],
            #     }
            mu, mu_target, logstd, _, e, e_gt, _ = self.model._actor_critic(input_dict)

            # mse loss
            latent_mse_loss = ((e - e_gt.detach()) ** 2).mean()
            action_mse_loss = ((mu - mu_target.detach()) ** 2).mean()
            
            # Negative log liklihood loss
            sigma = torch.exp(logstd)
            distr = torch.distributions.Normal(mu, sigma)
            selected_action = distr.sample()
            entropy_loss = distr.entropy().mean()
            neglogp_loss = -distr.log_prob(mu_target).mean()

            l2_norms = [torch.sum(torch.square(w)) for w in self.trainable_params]
            l2_norm = sum(l2_norms) / 2
            assert isinstance(l2_norm, torch.Tensor)

            if self.trainable_modules == 'prioprio_adapt':
                total_loss = latent_mse_loss 
            elif self.trainable_modules == 'prioprio_adapt_policy':
                # total_loss = latent_mse_loss + action_mse_loss
                total_loss = latent_mse_loss + neglogp_loss - 0.001 * entropy_loss + 0.0 * l2_norm
                # total_loss = neglogp_loss - 0.001 * entropy_loss + 0.0 * l2_norm
            else:
                total_loss = action_mse_loss 
                # total_loss = neglogp_loss - 0.001 * entropy_loss + 0.0 * l2_norm

            self.optim.zero_grad()
            total_loss.backward()
            self.optim.step()

            # Uncomment: to activate betra scheduling of action
            # if self.trainable_modules == 'prioprio_adapt':
            #     action = torch.clamp(mu.detach(), -1.0, 1.0)
            # else:
            #     # Get action: replaces mu target with my for beta % of times
            #     beta = self.beta_schedular(self.agent_steps)
            #     mask = torch.rand(self.num_actors, device=self.device) > beta
            #     action = torch.where(mask[:, None], mu.detach(), mu_target.detach())
            #     action = torch.clamp(action, -1.0, 1.0)

            action = torch.clamp(mu.detach(), -1.0, 1.0)
            
            obs_dict, r, done, infos = self.env.step(action)
            self.agent_steps += self.batch_size

            # ---- statistics
            self.step_reward += r
            self.step_length += 1
            done_indices = done.nonzero(as_tuple=False)
            self.mean_eps_reward.update(self.step_reward[done_indices])
            self.mean_eps_length.update(self.step_length[done_indices])

            not_dones = 1.0 - done.float()
            self.step_reward = self.step_reward * not_dones
            self.step_length = self.step_length * not_dones

            assert isinstance(infos, dict), 'Info Should be a Dict'
            self.extra_info = {}
            for k, v in infos.items():
                # only log scalars
                if isinstance(v, float) or isinstance(v, int) or (isinstance(v, torch.Tensor) and len(v.shape) == 0):
                    self.extra_info[k] = v

            self.log_tensorboard(latent_mse_loss, action_mse_loss, neglogp_loss)

            if self.agent_steps % 1e8 == 0:
                self.save(os.path.join(self.nn_dir, f'{self.agent_steps // 1e8}00m'))
                self.save(os.path.join(self.nn_dir, f'last'))

            # TODO: currently an error in saving model when beta scheding is used
            mean_rewards = self.mean_eps_reward.get_mean()
            if mean_rewards > self.best_rewards:
                self.save(os.path.join(self.nn_dir, f'best'))
                self.best_rewards = mean_rewards

            all_fps = self.agent_steps / (time.time() - _t)
            last_fps = self.batch_size / (time.time() - _last_t)
            _last_t = time.time()
            success_cons_value = self.extra_info['metrics/successes_cons']
            info_string = f'Agent Steps: {int(self.agent_steps // 1e6):04}M | FPS: {all_fps:.1f} | ' \
                          f'Last FPS: {last_fps:.1f} | ' \
                           f'Current Best: {self.best_rewards:.2f} ' \
                           f'Consecutive Successes: {success_cons_value}'
            tprint(info_string)
    
    def collect_rollouts(self):
        self.set_eval()
        for _ in range(self.horizon_length):
            input_dict = {
                'obs': self.running_mean_std(self.obs_dict['obs']).detach(),
                'priv_info': self.obs_dict['priv_obs'],
                'proprio_hist': self.sa_mean_std(self.obs_dict['history_obs'].detach()),
            }
            mu, mu_target, logstd, _, _, e_gt, _ = self.model._actor_critic(input_dict)
            self.storage.add_obs(self.obs_dict['obs'], None, self.obs_dict['priv_obs'], self.obs_dict['history_obs'], expert_action=mu_target, expert_latent=e_gt)
            # else:
            #     input_dict = {
            #         'obs': self.running_mean_std(self.obs_dict['obs']).detach(),
            #         'states': self.state_mean_std(self.obs_dict['states'].detach()),
            #         'priv_info': self.obs_dict['priv_obs'],
            #     }
            #     mu, mu_target, logstd, _, _, e_gt, _ = self.model._actor_critic(input_dict)
            #     self.storage.add_obs(self.obs_dict['obs'], self.obs_dict['states'], self.obs_dict['priv_obs'], None, expert_action=mu_target, expert_latent=e_gt)

            # if self.trainable_modules == 'prioprio_adapt':
            #     action = torch.clamp(mu.detach(), -1.0, 1.0)
            # else:
            #     # Get action: replaces mu_target with mu for beta % of times
            #     beta = self.beta_schedular(self.agent_steps)
            #     mask = torch.rand(self.num_actors, device=self.device) > beta
            #     action = torch.where(mask[:, None], mu.detach(), mu_target.detach())
            #     action = torch.clamp(action, -1.0, 1.0)

            action = torch.clamp(mu.detach(), -1.0, 1.0)
            self.obs_dict, r, done, info = self.env.step(action)
            self.agent_steps += self.batch_size // self.horizon_length

            # ---- statistics
            self.step_reward += r
            self.step_length += 1
            done_indices = done.nonzero(as_tuple=False)
            self.mean_eps_reward.update(self.step_reward[done_indices])
            self.mean_eps_length.update(self.step_length[done_indices])

            not_dones = 1.0 - done.float()
            self.step_reward = self.step_reward * not_dones
            self.step_length = self.step_length * not_dones

            assert isinstance(info, dict), 'Info Should be a Dict'
            self.extra_info = {}
            for k, v in info.items():
                # only log scalars
                if isinstance(v, float) or isinstance(v, int) or (isinstance(v, torch.Tensor) and len(v.shape) == 0):
                    self.extra_info[k] = v

            self.writer.add_scalar('episode_rewards/step', self.mean_eps_reward.get_mean(), self.agent_steps)
            self.writer.add_scalar('episode_lengths/step', self.mean_eps_length.get_mean(), self.agent_steps)
            for k, v in self.extra_info.items():
                self.writer.add_scalar(f'{k}', v, self.agent_steps)

    def update_model(self):
        self.set_train()
        # self.running_mean_std.train()
        # self.model.train()
        # self.sa_mean_std.train()
        latent_losses = []
        act_losses = []
        for _ in range(0, self.mini_epochs_num):
            for batches in self.storage.mini_batch_generator_inorder(self.num_minibatches):
                obs_batch, states_batch, priv_info_batch, proprio_hist_batch, expert_action_batch, expert_latent_batch = batches

                if self.trainable_modules == 'prioprio_adapt' or self.trainable_modules == 'prioprio_adapt_policy':
                    input_dict = {
                        'obs': self.running_mean_std(obs_batch),
                        'proprio_hist': self.sa_mean_std(proprio_hist_batch),
                    }
                else:
                    input_dict = {
                        'obs': self.running_mean_std(obs_batch),
                        'states': self.state_mean_std(states_batch),
                        'priv_info': priv_info_batch,
                    }
                mu, _, logstd, _, e, _, _ = self.model._actor_critic(input_dict)

                # mse loss
                latent_mse_loss = ((e - expert_latent_batch.detach()) ** 2).mean()
                action_mse_loss = ((mu - expert_action_batch.detach()) ** 2).mean()

                if self.trainable_modules == 'prioprio_adapt':
                    total_loss = latent_mse_loss 
                elif self.trainable_modules == 'prioprio_adapt_policy':
                    total_loss = latent_mse_loss + action_mse_loss
                else:
                    total_loss = action_mse_loss 

                self.optim.zero_grad()
                total_loss.backward()
                self.optim.step()

                latent_losses.append(latent_mse_loss)
                act_losses.append(action_mse_loss)

        return latent_losses, act_losses
    
    def train_in_batches(self):
        _t = time.time()
        _last_t = time.time()

        self.obs_dict = self.env.reset()
        self.agent_steps += self.batch_size
        while self.agent_steps <= self.max_agent_steps:
            self.collect_rollouts()

            mean_rewards = self.mean_eps_reward.get_mean()
            if mean_rewards > self.best_rewards:
                self.save(os.path.join(self.nn_dir, f'best'))
                self.best_rewards = mean_rewards
                
            all_fps = self.agent_steps / (time.time() - _t)
            last_fps = self.batch_size / (time.time() - _last_t)
            _last_t = time.time()
            info_string = f'Agent Steps: {int(self.agent_steps // 1e6):04}M | FPS: {all_fps:.1f} | ' \
                          f'Last FPS: {last_fps:.1f} | ' \
                          f'Current Best: {self.best_rewards:.2f}'
            tprint(info_string)

            latent_losses, act_losses = self.update_model()
            self.storage.clear()

            self.writer.add_scalar('losses/latent_mse_loss', torch.mean(torch.stack(latent_losses)).item(), self.agent_steps)
            self.writer.add_scalar('losses/action_mse_loss', torch.mean(torch.stack(act_losses)).item(), self.agent_steps)

        print('Max agent steps reached, saving model')
        self.save(os.path.join(self.nn_dir, 'last'))
    
    def log_tensorboard(self, latent_mse_loss, action_mse_loss, neglogp_loss):
        self.writer.add_scalar('episode_rewards/step', self.mean_eps_reward.get_mean(), self.agent_steps)
        self.writer.add_scalar('episode_lengths/step', self.mean_eps_length.get_mean(), self.agent_steps)
        self.writer.add_scalar('losses/latent_mse_loss', latent_mse_loss, self.agent_steps)
        self.writer.add_scalar('losses/action_mse_loss', action_mse_loss, self.agent_steps)
        self.writer.add_scalar('losses/neglogp_loss', neglogp_loss, self.agent_steps)
        for k, v in self.extra_info.items():
            self.writer.add_scalar(f'{k}', v, self.agent_steps)

    def restore_train(self, fn):
        checkpoint = torch.load(fn)
        cprint('careful, using non-strict matching', 'red', attrs=['bold'])
        # if self.trainable_modules == 'student_policy':
        #     filtered_model_checkpoint = {k: v for k, v in checkpoint['model'].items() if 'actor_policy_student' not in k}
        #     print('Loading layer: ', filtered_model_checkpoint.keys())
        #     self.model.load_state_dict(filtered_model_checkpoint, strict=False)
        # else:
        #     print('Loading full model')
        print('Loading model with keys: ', checkpoint['model'].keys())
        self.model.load_state_dict(checkpoint['model'], strict=False)
        self.model.copy_student_policy()

        if 'running_mean_std' in checkpoint:
            print('Loading running_mean_std')
            self.running_mean_std.load_state_dict(checkpoint['running_mean_std'])

        if 'sa_mean_std' in checkpoint:
            print('Loading sa_mean_std')
            self.sa_mean_std.load_state_dict(checkpoint['sa_mean_std'])
            self.sa_mean_std.eval()

        # # Restore the optimizer and scheduler state
        # if 'optimizer' in checkpoint and self.optimizer:
        #     print('Loading optimizer state')
        #     self.optimizer.load_state_dict(checkpoint['optimizer'])
        # if 'current_lr' in checkpoint:
        #     self.current_lr = checkpoint['current_lr']
        #     print(f'Loaded current_lr: {self.current_lr}')

        # if 'kl_threshold' in checkpoint:
        #     self.scheduler.kl_threshold = checkpoint['kl_threshold']
        #     print(f'Loaded kl_threshold: {self.scheduler.kl_threshold}')

        # if 'state_mean_std' in checkpoint:
        #     print('Loading state_mean_std')
        #     self.state_mean_std.load_state_dict(checkpoint['state_mean_std'])
        #     self.state_mean_std.eval()

    def restore_test(self, fn):
        if not fn:
            return
        checkpoint = torch.load(fn)
        self.running_mean_std.load_state_dict(checkpoint['running_mean_std'])
        self.model.load_state_dict(checkpoint['model'])
        # if 'state_mean_std' in checkpoint:
        #     self.state_mean_std.load_state_dict(checkpoint['state_mean_std'])
        if 'sa_mean_std' in checkpoint:
            self.sa_mean_std.load_state_dict(checkpoint['sa_mean_std'])

    def save(self, name):
        weights = {
            'model': self.model.state_dict(),
        }
        if self.running_mean_std:
            weights['running_mean_std'] = self.running_mean_std.state_dict()
        # if self.state_mean_std:
        #     weights['state_mean_std'] = self.state_mean_std.state_dict()
        if self.sa_mean_std:
            weights['sa_mean_std'] = self.sa_mean_std.state_dict()
        torch.save(weights, f'{name}.pth')