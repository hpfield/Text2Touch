# --------------------------------------------------------
# In-Hand Object Rotation via Rapid Motor Adaptation
# https://arxiv.org/abs/2210.04887
# Copyright (c) 2022 Haozhi Qi
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
# Based on: RLGames
# Copyright (c) 2019 Denys88
# Licence under MIT License
# https://github.com/Denys88/rl_games/
# --------------------------------------------------------

import os
import time
import torch

from smg_gym.utils.ppo_adapt_utils.ppo.experience import ExperienceBuffer
from smg_gym.utils.ppo_adapt_utils.models.models import ActorCritic
from smg_gym.utils.ppo_adapt_utils.models.running_mean_std import RunningMeanStd

from smg_gym.utils.ppo_adapt_utils.misc import AverageScalarMeter

from tensorboardX import SummaryWriter

#! For checking efficiency
from torch.profiler import profile, record_function, ProfilerActivity
import torch.cuda.profiler as profiler

class PPO(object):
    def __init__(self, env, output_dif, full_config):
        self.device = full_config['rl_device']
        self.network_config = full_config.train.network
        self.ppo_config = full_config.train.ppo
        self.use_proprio_hist_teacher = self.ppo_config['use_proprio_hist_teacher']
        # ---- build environment ----
        self.env = env
        self.num_actors = self.ppo_config['num_actors']
        action_space = self.env.action_space
        self.actions_num = action_space.shape[0]
        self.actions_low = torch.from_numpy(action_space.low.copy()).float().to(self.device)
        self.actions_high = torch.from_numpy(action_space.high.copy()).float().to(self.device)
        self.observation_space = self.env.observation_space
        self.obs_shape = self.observation_space.shape
        self.state_space = self.env.state_space
        self.state_shape = self.state_space.shape
        # ---- Priv Info ----
        self.priv_info = self.ppo_config['priv_info']
        self.priv_info_dim = self.env.num_priv_obs
        self.proprio_adapt = self.ppo_config['proprio_adapt']
        self.priv_info_embed_dim = self.ppo_config['priv_info_embed_dim']
        self.proprio_hist_dim = self.env.history_obs_size
        self.trainable_modules = self.ppo_config['trainable_modules']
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
            'proprio_hist_dim': self.proprio_hist_dim,
            'priv_info_embed_dim': self.priv_info_embed_dim,
            'trainable_modules': self.trainable_modules,
            'rnn_params': self.rnn_params,
            'num_seqs': self.num_actors,
            'use_proprio_hist_teacher': self.use_proprio_hist_teacher,
        }
        self.model = ActorCritic(net_config)
        self.model.to(self.device)
        print('Actor Critic Model: ', self.model)
        self.running_mean_std = RunningMeanStd(self.obs_shape).to(self.device)
        self.sa_mean_std = RunningMeanStd(self.proprio_hist_dim).to(self.device) if (self.proprio_adapt or self.use_proprio_hist_teacher) else None
        self.value_mean_std = RunningMeanStd((1,)).to(self.device)
         #! Ensuring vars are floats for GPU optimisation
        self.e_clip = float(self.ppo_config['e_clip'])
        self.clip_value = float(self.ppo_config['clip_value'])
        self.entropy_coef = float(self.ppo_config['entropy_coef'])
        self.critic_coef = float(self.ppo_config['critic_coef'])
        self.bounds_loss_coef = float(self.ppo_config['bounds_loss_coef'])
        self.gamma = float(self.ppo_config['gamma'])
        self.tau = float(self.ppo_config['tau'])
        self.grad_norm = float(self.ppo_config['grad_norm'])
        self.reward_scale = float(self.ppo_config['reward_scale'])
        self.last_lr = float(self.ppo_config['learning_rate'])
        # ---- Output Dir ----
        # allows us to specify a folder where all experiments will reside
        self.output_dir = output_dif
        if not self.proprio_adapt:
            self.nn_dir = os.path.join(self.output_dir, 'stage1_nn')
            self.tb_dif = os.path.join(self.output_dir, 'stage1_tb')
        else:
            self.nn_dir = os.path.join(self.output_dir, self.trainable_modules + '_' + 'stage3_nn')
            self.tb_dif = os.path.join(self.output_dir, self.trainable_modules + '_' + 'stage3_tb')
        os.makedirs(self.nn_dir, exist_ok=True)
        os.makedirs(self.tb_dif, exist_ok=True)
        # ---- Optim ----
        # self.last_lr = float(self.ppo_config['learning_rate'])
        self.weight_decay = self.ppo_config.get('weight_decay', 0.0)
        if not self.proprio_adapt:
            trainable_params = self.model.parameters()
        else:
            trainable_module_names = ['actor_policy_student']
            trainable_params = []
            trainable_param_names = []
            for name, p in self.model.named_parameters():
                if any([s in name for s in trainable_module_names]):
                    trainable_params.append(p)
                    trainable_param_names.append(name)
                else:
                    p.requires_grad = False
            if not full_config.test:
                print('Training following layers: ', trainable_param_names)
        self.optimizer = torch.optim.Adam(trainable_params, self.last_lr, weight_decay=self.weight_decay)

        # ---- PPO Train Param ----
        # self.reward_scale = self.ppo_config['reward_scale']
        # self.e_clip = self.ppo_config['e_clip']
        # self.clip_value = self.ppo_config['clip_value']
        # self.entropy_coef = self.ppo_config['entropy_coef']
        # self.critic_coef = self.ppo_config['critic_coef']
        # self.bounds_loss_coef = self.ppo_config['bounds_loss_coef']
        # self.gamma = self.ppo_config['gamma']
        # self.tau = self.ppo_config['tau']
        self.truncate_grads = self.ppo_config['truncate_grads']
        # self.grad_norm = self.ppo_config['grad_norm']
        self.value_bootstrap = self.ppo_config['value_bootstrap']
        self.normalize_advantage = self.ppo_config['normalize_advantage']
        self.normalize_input = self.ppo_config['normalize_input']
        self.normalize_value = self.ppo_config['normalize_value']
        # ---- PPO Collect Param ----
        self.horizon_length = self.ppo_config['horizon_length']
        self.seq_len = self.ppo_config['seq_length']
        self.batch_size = self.horizon_length * self.num_actors
        print(f'Horizon length: {self.horizon_length}, num_actors: {self.num_actors}')
        self.minibatch_size = self.ppo_config['minibatch_size']
        self.num_minibatches = self.batch_size // self.minibatch_size
        self.mini_epochs_num = self.ppo_config['mini_epochs']
        print(f'Batch size: {self.batch_size}, minibatch size: {self.minibatch_size}: batch_size/minibatch_size = {self.batch_size/self.minibatch_size}')
        assert self.batch_size % self.minibatch_size == 0 or full_config.test
        # ---- scheduler ----
        self.kl_threshold = self.ppo_config['kl_threshold']
        self.scheduler = AdaptiveScheduler(self.kl_threshold)
        # ---- Snapshot
        self.save_freq = self.ppo_config['save_frequency']
        self.save_best_after = self.ppo_config['save_best_after']
        # ---- Tensorboard Logger ----
        self.extra_info = {}
        if self.ppo_config['write_stats']:
            writer = SummaryWriter(self.tb_dif)
            self.writer = writer
        self.episode_rewards = AverageScalarMeter(100)
        self.episode_lengths = AverageScalarMeter(100)
        self.obs = None
        self.epoch_num = 0
        self.storage = ExperienceBuffer(
            self.num_actors, self.horizon_length, self.batch_size, self.minibatch_size, self.obs_shape[0],
            self.actions_num, self.priv_info_dim, self.proprio_hist_dim, self.proprio_adapt, self.use_proprio_hist_teacher, self.is_rnn, self.seq_len, self.device,
        )
        batch_size = self.num_actors
        current_rewards_shape = (batch_size, 1)
        self.current_rewards = torch.zeros(current_rewards_shape, dtype=torch.float32, device=self.device)
        self.current_lengths = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        self.dones = torch.ones((batch_size,), dtype=torch.uint8, device=self.device)
        self.rnn_states = None

        # Initialise rnn training
        if self.is_rnn:
            self.rnn_states = self.model.get_default_rnn_state()
            self.rnn_states = [s.to(self.device) for s in self.rnn_states]

            total_agents = self.num_actors
            num_seqs = self.horizon_length // self.seq_len
            assert((self.horizon_length * total_agents // self.num_minibatches) % self.seq_len == 0)
            self.mb_rnn_states = [torch.zeros((num_seqs, s.size()[0], total_agents, s.size()[2]), dtype = torch.float32, device=self.device) for s in self.rnn_states]
        
        self.agent_steps = 0
        self.max_agent_steps = self.ppo_config['max_agent_steps']
        if not full_config.test:
            print('Training for {} steps'.format(self.max_agent_steps))
        self.best_rewards = -10000
        # ---- Timing
        self.data_collect_time = 0
        self.rl_train_time = 0
        self.all_time = 0

    def write_stats(self, a_losses, c_losses, b_losses, entropies, kls):
        self.writer.add_scalar('performance/RLTrainFPS', self.agent_steps / self.rl_train_time, self.agent_steps)
        self.writer.add_scalar('performance/EnvStepFPS', self.agent_steps / self.data_collect_time, self.agent_steps)

        self.writer.add_scalar('losses/actor_loss', torch.mean(torch.stack(a_losses)).item(), self.agent_steps)
        self.writer.add_scalar('losses/bounds_loss', torch.mean(torch.stack(b_losses)).item(), self.agent_steps)
        self.writer.add_scalar('losses/critic_loss', torch.mean(torch.stack(c_losses)).item(), self.agent_steps)
        self.writer.add_scalar('losses/entropy', torch.mean(torch.stack(entropies)).item(), self.agent_steps)

        self.writer.add_scalar('info/last_lr', self.last_lr, self.agent_steps)
        self.writer.add_scalar('info/e_clip', self.e_clip, self.agent_steps)
        self.writer.add_scalar('info/kl', torch.mean(torch.stack(kls)).item(), self.agent_steps)

        for k, v in self.extra_info.items():
            self.writer.add_scalar(f'{k}', v, self.agent_steps)

    def set_eval(self):
        self.model.eval()
        if self.normalize_input:
            self.running_mean_std.eval()
            if self.sa_mean_std:
                self.sa_mean_std.eval()
        if self.normalize_value:
            self.value_mean_std.eval()

    def set_train(self):
        self.model.train()
        if self.normalize_input:
            self.running_mean_std.train()
            if self.sa_mean_std:
                self.sa_mean_std.train()
        if self.normalize_value:
            self.value_mean_std.train()

    def model_act(self, obs_dict):
        processed_obs = self.running_mean_std(obs_dict['obs'])
        if not (self.proprio_adapt or self.use_proprio_hist_teacher):
            if self.priv_info:
                input_dict = {
                    'obs': processed_obs,
                    'priv_info': obs_dict['priv_obs'],
                    'rnn_states': self.rnn_states,
                }
            else:
                input_dict = {
                    'obs': processed_obs,
                    'rnn_states': self.rnn_states,
                }
        else:
            input_dict = {
                'obs': processed_obs,
                'proprio_hist': self.sa_mean_std(obs_dict['history_obs']),
                'rnn_states': self.rnn_states,
            }
        res_dict = self.model.act(input_dict)
        res_dict['values'] = self.value_mean_std(res_dict['values'], True)
        return res_dict

    def train(self):
        _t = time.time()
        _last_t = time.time()
        # Modified to handle loading checkpoint
        if self.obs is None:
            self.obs = self.env.reset()
        self.agent_steps = self.batch_size
        
        while self.agent_steps < self.max_agent_steps:
            self.epoch_num += 1
            a_losses, c_losses, b_losses, entropies, kls = self.train_epoch()
            self.storage.data_dict = None

            all_fps = self.agent_steps / (time.time() - _t)
            last_fps = self.batch_size / (time.time() - _last_t)
            _last_t = time.time()
            # print every 10 epoch
            if self.epoch_num % 10 == 0:
                info_string = f'Agent Steps: {int(self.agent_steps // 1e6):04}M | FPS: {all_fps:.1f} | ' \
                            f'Epoch Num: {self.epoch_num} | ' \
                            f'Collect Time: {self.data_collect_time / 60:.1f} min | ' \
                            f'Consecutive Successes: {float(self.extra_info["metrics/successes_cons"]):.2f}'
                print(info_string)
                # print(self.model.actor_policy.mu.weight[0][:10])
                # print(self.model.actor_policy_student.mu.weight[0][:10])

            self.write_stats(a_losses, c_losses, b_losses, entropies, kls)

            mean_rewards = self.episode_rewards.get_mean()
            mean_lengths = self.episode_lengths.get_mean()
            self.writer.add_scalar('episode_rewards/step', mean_rewards, self.agent_steps)
            self.writer.add_scalar('episode_lengths/step', mean_lengths, self.agent_steps)
            checkpoint_name = f'ep_{self.epoch_num}_step_{int(self.agent_steps // 1e6):04}M_reward_{mean_rewards:.2f}'

            if self.save_freq > 0:
                if self.epoch_num % self.save_freq == 0:
                    self.save(os.path.join(self.nn_dir, checkpoint_name))
                    self.save(os.path.join(self.nn_dir, 'last'))

            if mean_rewards > self.best_rewards and self.epoch_num >= self.save_best_after:
                print(f'save current best reward: {mean_rewards:.2f}')
                self.best_rewards = mean_rewards
                self.save(os.path.join(self.nn_dir, 'best'))

        print('max steps achieved')


    def save(self, name):
        weights = {
            'model': self.model.state_dict(),
        }
        if self.running_mean_std:
            weights['running_mean_std'] = self.running_mean_std.state_dict()
        if self.sa_mean_std:
            weights['sa_mean_std'] = self.sa_mean_std.state_dict()
        if self.value_mean_std:
            weights['value_mean_std'] = self.value_mean_std.state_dict()
        # Save the optimizer and scheduler state
        if self.optimizer:
            weights['optimizer'] = self.optimizer.state_dict()
        weights['current_lr'] = self.last_lr
        weights['kl_threshold'] = self.scheduler.kl_threshold

        # Save the environment state
        #weights['env_state'] = self.env.get_state()

        torch.save(weights, f'{name}.pth')

    def restore_train(self, fn):
        if not fn:
            print('No Filename')
            return
        
        checkpoint = torch.load(fn, map_location=self.device)
        old_sd = checkpoint['model']  # The old parameter dict
        
        if self.use_proprio_hist_teacher:
            new_sd = self.model.state_dict()
            for old_key, old_value in old_sd.items():
                new_key = None

                if old_key.startswith("student_encoder."):
                    new_key = old_key.replace("student_encoder.", "proprio_encoder.")

                # Also rename "actor_policy_student.*" -> "actor_policy.*"
                elif old_key.startswith("actor_policy_student."):
                    new_key = old_key.replace("actor_policy_student.", "actor_policy.")

                if new_key is not None and new_key in new_sd:
                    # Check that the tensor shapes match exactly
                    if old_value.shape == new_sd[new_key].shape:
                        new_sd[new_key] = old_value
                        print(f"Loaded weight for '{new_key}' (from '{old_key}') with shape {old_value.shape}.")
                    else:
                        print(f"Skipping {old_key} -> {new_key} due to shape mismatch: "
                            f"{old_value.shape} vs. {new_sd[new_key].shape}")
                # else: we skip any leftover teacher keys or mismatched names

            self.model.load_state_dict(new_sd)
        else:
            self.model.load_state_dict(old_sd)

            if 'value_mean_std' in checkpoint:
                print('Loading value_mean_std')
                self.value_mean_std.load_state_dict(checkpoint['value_mean_std'])

            if 'optimizer' in checkpoint and self.optimizer:
                print('Loading optimizer state')
                self.optimizer.load_state_dict(checkpoint['optimizer'])
                print(f'Loaded current_lr: {self.optimizer.param_groups[0]["lr"]}')

            if 'current_lr' in checkpoint:
                self.current_lr = checkpoint['current_lr']
                print(f'Loaded current_lr: {self.current_lr}')

            if 'kl_threshold' in checkpoint:
                self.scheduler.kl_threshold = checkpoint['kl_threshold']
                print(f'Loaded kl_threshold: {self.scheduler.kl_threshold}')

        if 'running_mean_std' in checkpoint:
            print('Loading running_mean_std')
            self.running_mean_std.load_state_dict(checkpoint['running_mean_std'])

        if 'sa_mean_std' in checkpoint:
            print('Loading sa_mean_std')
            self.sa_mean_std.load_state_dict(checkpoint['sa_mean_std'])

        # Load environment state if it exists
        if 'env_state' in checkpoint:
            print('Loading environment state')
            self.env.set_state(checkpoint['env_state'])
            self.obs = self.env.compute_observations()
        else:
            print('No environment state found in checkpoint, resetting environment')
            self.obs = self.env.reset()


    def restore_test(self, fn):
        checkpoint = torch.load(fn, map_location=self.device)
        old_sd = checkpoint['model']
        if self.use_proprio_hist_teacher:
            new_sd = self.model.state_dict()
            replaced_count = 0
            for old_key, old_value in old_sd.items():
                new_key = None
                if old_key.startswith("student_encoder."):
                    new_key = old_key.replace("student_encoder.", "proprio_encoder.")
                elif old_key.startswith("actor_policy_student."):
                    new_key = old_key.replace("actor_policy_student.", "actor_policy.")
                if new_key and new_key in new_sd:
                    if old_value.shape == new_sd[new_key].shape:
                        new_sd[new_key] = old_value
                        replaced_count += 1
                        print(f"Loaded weight for '{new_key}' (from '{old_key}') with shape {old_value.shape}.")
                    else:
                        print(f"Shape mismatch for '{new_key}': checkpoint {old_value.shape}, model {new_sd[new_key].shape}. Skipping update.")
            if replaced_count > 0:
                self.model.load_state_dict(new_sd)
                print(f"Restoration complete: {replaced_count} weights updated.")
            else:
                print("No keys required replacing, loading checkpoint directly.")
                self.model.load_state_dict(old_sd)
        else:
            self.model.load_state_dict(old_sd)
        if self.normalize_input:
            self.running_mean_std.load_state_dict(checkpoint['running_mean_std'])
            print('Loaded running_mean_std')
            if self.sa_mean_std:
                self.sa_mean_std.load_state_dict(checkpoint['sa_mean_std'])
                print('Loaded sa_mean_std')



    def get_action(self, obs_dict):
        if not (self.proprio_adapt or self.use_proprio_hist_teacher):
            input_dict = {
                'obs': self.running_mean_std(obs_dict['obs']),
                'priv_info': obs_dict['priv_obs'],
                'rnn_states': self.rnn_states,
            }
        else:
            input_dict = {
                'obs': self.running_mean_std(obs_dict['obs']),
                'proprio_hist': self.sa_mean_std(obs_dict['history_obs']),
                'rnn_states': self.rnn_states,
            }
        mu, states = self.model.act_inference(input_dict)
        return mu, states

    def test(self):
        self.set_eval()
        obs_dict = self.env.reset()
        while True:
            mu, states = self.get_action(obs_dict)
            mu = torch.clamp(mu, -1.0, 1.0)
            obs_dict, r, done, info = self.env.step(mu)
            self.rnn_states = states
            done_indices = done.nonzero(as_tuple=False)
            if len(done_indices) > 0:
                # zero rnn on done
                if self.is_rnn:
                    for s in self.rnn_states:
                        s[:, done_indices, :] = s[:, done_indices, :] * 0.0

    def train_epoch(self):
        # collect minibatch data
        _t = time.time()
        self.set_eval()
        if not self.is_rnn:
            self.play_steps()
        else:
            self.play_steps_rnn()
        self.data_collect_time += (time.time() - _t)
        # update network
        _t = time.time()
        self.set_train()
        a_losses, b_losses, c_losses = [], [], []
        entropies, kls = [], []
        for _ in range(0, self.mini_epochs_num):
            ep_kls = []
            for i in range(len(self.storage)):
                value_preds, old_action_log_probs, advantage, old_mu, old_sigma, \
                    returns, actions, obs, priv_info, proprio_hist, dones, rnn_states = self.storage[i]
                obs = self.running_mean_std(obs)
                # print('Shape of proprio_hist before sa_mean_std:', proprio_hist.shape)
                # print('Shape of proprio_hist after sa_mean_std:', self.sa_mean_std(proprio_hist).shape)

                if not (self.proprio_adapt or self.use_proprio_hist_teacher):
                    batch_dict = {
                        'prev_actions': actions,
                        'obs': obs,
                        'priv_info': priv_info,
                    }
                else:
                    batch_dict = {
                        'prev_actions': actions,
                        'obs': obs,
                        'proprio_hist': self.sa_mean_std(proprio_hist),
                    }

                if self.is_rnn:
                    batch_dict['rnn_states'] = rnn_states
                    batch_dict['seq_length'] = self.seq_len
                    batch_dict['dones'] = dones

                res_dict = self.model(batch_dict)
                action_log_probs = res_dict['prev_neglogp']
                values = res_dict['values']
                entropy = res_dict['entropy']
                mu = res_dict['mus']
                sigma = res_dict['sigmas']

                # actor loss
                ratio = torch.exp(old_action_log_probs - action_log_probs)
                surr1 = advantage * ratio
                surr2 = advantage * torch.clamp(ratio, 1.0 - self.e_clip, 1.0 + self.e_clip)
                a_loss = torch.max(-surr1, -surr2)
                # critic loss
                value_pred_clipped = value_preds + (values - value_preds).clamp(-self.e_clip, self.e_clip)
                value_losses = (values - returns) ** 2
                value_losses_clipped = (value_pred_clipped - returns) ** 2
                c_loss = torch.max(value_losses, value_losses_clipped)
                # bounded loss
                if self.bounds_loss_coef > 0:
                    soft_bound = 1.1
                    # Bound config in rl games code
                    mu_loss_high = torch.clamp_min(mu - soft_bound, 0.0) ** 2
                    mu_loss_low = torch.clamp_max(mu + soft_bound, 0.0) ** 2
                    # Bound config in original hora code
                    # mu_loss_high = torch.clamp_max(mu - soft_bound, 0.0) ** 2
                    # mu_loss_low = torch.clamp_max(-mu + soft_bound, 0.0) ** 2
                    b_loss = (mu_loss_low + mu_loss_high).sum(axis=-1)
                else:
                    b_loss = torch.tensor(0.0, device=self.device)

                a_loss, c_loss, entropy, b_loss = [torch.mean(loss) for loss in [a_loss, c_loss, entropy, b_loss]]

                loss = a_loss + 0.5 * c_loss * self.critic_coef - entropy * self.entropy_coef + b_loss * self.bounds_loss_coef

                # if self.use_proprio_hist_teacher and self.agent_steps <= 5e6:
                #     pass
                # else:
                #     self.optimizer.zero_grad()
                #     loss.backward()
                #     if self.truncate_grads:
                #         torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm)
                #     self.optimizer.step()
                
                self.optimizer.zero_grad()
                loss.backward()
                if self.truncate_grads:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    kl_dist = policy_kl(mu.detach(), sigma.detach(), old_mu, old_sigma)

                kl = kl_dist
                a_losses.append(a_loss)
                c_losses.append(c_loss)
                ep_kls.append(kl)
                entropies.append(entropy)
                if self.bounds_loss_coef is not None:
                    b_losses.append(b_loss)

                self.storage.update_mu_sigma(mu.detach(), sigma.detach())

            av_kls = torch.mean(torch.stack(ep_kls))
            self.last_lr = self.scheduler.update(self.last_lr, av_kls.item())
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.last_lr
            kls.append(av_kls)

        self.rl_train_time += (time.time() - _t)
        return a_losses, c_losses, b_losses, entropies, kls
    

    def play_steps(self):
        for n in range(self.horizon_length):
            res_dict = self.model_act(self.obs)
            # collect o_t
            self.storage.update_data('obses', n, self.obs['obs'])
            if self.priv_info:
                self.storage.update_data('priv_info', n, self.obs['priv_obs'])
            if self.proprio_adapt or self.use_proprio_hist_teacher:
                self.storage.update_data('proprio_hist', n, self.obs['history_obs'])
            for k in ['actions', 'neglogpacs', 'values', 'mus', 'sigmas']:
                self.storage.update_data(k, n, res_dict[k])
            # do env step
            actions = torch.clamp(res_dict['actions'], -1.0, 1.0)
            self.obs, rewards, self.dones, infos = self.env.step(actions)
            rewards = rewards.unsqueeze(1)
            # update dones and rewards after env step
            self.storage.update_data('dones', n, self.dones)
            shaped_rewards = self.reward_scale * rewards.clone()
            if self.value_bootstrap and 'time_outs' in infos:
                shaped_rewards += self.gamma * res_dict['values'] * infos['time_outs'].unsqueeze(1).float()
            self.storage.update_data('rewards', n, shaped_rewards)

            self.current_rewards += rewards
            self.current_lengths += 1
            done_indices = self.dones.nonzero(as_tuple=False)
            self.episode_rewards.update(self.current_rewards[done_indices])
            self.episode_lengths.update(self.current_lengths[done_indices])

            assert isinstance(infos, dict), 'Info Should be a Dict'
            self.extra_info = {}
            for k, v in infos.items():
                # only log scalars
                if isinstance(v, float) or isinstance(v, int) or (isinstance(v, torch.Tensor) and len(v.shape) == 0):
                    self.extra_info[k] = v

            not_dones = 1.0 - self.dones.float()

            self.current_rewards = self.current_rewards * not_dones.unsqueeze(1)
            self.current_lengths = self.current_lengths * not_dones

        res_dict = self.model_act(self.obs)
        last_values = res_dict['values']

        self.agent_steps += self.batch_size
        self.storage.computer_return(last_values, self.gamma, self.tau)
        self.storage.prepare_training()

        returns = self.storage.data_dict['returns']
        values = self.storage.data_dict['values']
        if self.normalize_value:
            self.value_mean_std.train()
            values = self.value_mean_std(values)
            returns = self.value_mean_std(returns)
            self.value_mean_std.eval()
        self.storage.data_dict['values'] = values
        self.storage.data_dict['returns'] = returns

    def play_steps_rnn(self):
        mb_rnn_states = self.mb_rnn_states

        for n in range(self.horizon_length):
            if n % self.seq_len == 0:
                for s, mb_s in zip(self.rnn_states, mb_rnn_states):
                    mb_s[n // self.seq_len,:,:,:] = s

            res_dict = self.model_act(self.obs)
            self.rnn_states = res_dict['rnn_states']
            self.storage.update_data('obses', n, self.obs['obs'])
            self.storage.update_data('priv_info', n, self.obs['priv_obs'])
            if self.proprio_adapt or self.use_proprio_hist_teacher:
                self.storage.update_data('proprio_hist', n, self.obs['history_obs'])

            for k in ['actions', 'neglogpacs', 'values', 'mus', 'sigmas']:
                self.storage.update_data(k, n, res_dict[k])

            # do env step
            actions = torch.clamp(res_dict['actions'], -1.0, 1.0)
            self.obs, rewards, self.dones, infos = self.env.step(actions)
            rewards = rewards.unsqueeze(1)

            # update dones and rewards after env step
            self.storage.update_data('dones', n, self.dones)
            
            shaped_rewards = self.reward_scale * rewards.clone()

            if self.value_bootstrap and 'time_outs' in infos:
               shaped_rewards += self.gamma * res_dict['values'] * infos['time_outs'].unsqueeze(1).float()

            self.storage.update_data('rewards', n, shaped_rewards)

            self.current_rewards += rewards
            self.current_lengths += 1
            done_indices = self.dones.nonzero(as_tuple=False)
            self.episode_rewards.update(self.current_rewards[done_indices])
            self.episode_lengths.update(self.current_lengths[done_indices])

            assert isinstance(infos, dict), 'Info Should be a Dict'
            self.extra_info = {}
            for k, v in infos.items():
                # only log scalars
                if isinstance(v, float) or isinstance(v, int) or (isinstance(v, torch.Tensor) and len(v.shape) == 0):
                    self.extra_info[k] = v

            if len(done_indices) > 0:
                for s in self.rnn_states:
                    s[:, done_indices, :] = s[:, done_indices, :] * 0.0
    
            not_dones = 1.0 - self.dones.float()

            self.current_rewards = self.current_rewards * not_dones.unsqueeze(1)
            self.current_lengths = self.current_lengths * not_dones

        res_dict = self.model_act(self.obs)
        last_values = res_dict['values']

        self.agent_steps += self.batch_size
        self.storage.computer_return(last_values, self.gamma, self.tau)
        self.storage.prepare_training()

        returns = self.storage.data_dict['returns']
        values = self.storage.data_dict['values']
        if self.normalize_value:
            self.value_mean_std.train()
            values = self.value_mean_std(values)
            returns = self.value_mean_std(returns)
            self.value_mean_std.eval()
        self.storage.data_dict['values'] = values
        self.storage.data_dict['returns'] = returns

        states = []
        for mb_s in mb_rnn_states:
            t_size = mb_s.size()[0] * mb_s.size()[2]
            h_size = mb_s.size()[3]
            states.append(mb_s.permute(1,2,0,3).reshape(-1,t_size, h_size))

        self.storage.data_dict['rnn_states'] = states

def policy_kl(p0_mu, p0_sigma, p1_mu, p1_sigma):
    c1 = torch.log(p1_sigma/p0_sigma + 1e-5)
    c2 = (p0_sigma ** 2 + (p1_mu - p0_mu) ** 2) / (2.0 * (p1_sigma ** 2 + 1e-5))
    c3 = -1.0 / 2.0
    kl = c1 + c2 + c3
    kl = kl.sum(dim=-1)  # returning mean between all steps of sum between all actions
    return kl.mean()


# from https://github.com/leggedrobotics/rsl_rl/blob/master/rsl_rl/algorithms/ppo.py
class AdaptiveScheduler(object):
    def __init__(self, kl_threshold=0.008):
        super().__init__()
        self.min_lr = 1e-6
        self.max_lr = 1e-2
        self.kl_threshold = kl_threshold

    def update(self, current_lr, kl_dist):
        lr = current_lr
        if kl_dist > (2.0 * self.kl_threshold):
            lr = max(current_lr / 1.5, self.min_lr)
        if kl_dist < (0.5 * self.kl_threshold):
            lr = min(current_lr * 1.5, self.max_lr)
        return lr
    