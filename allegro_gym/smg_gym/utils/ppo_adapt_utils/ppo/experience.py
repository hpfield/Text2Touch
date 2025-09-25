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

import gym
import torch
from torch.utils.data import Dataset
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

def transform_op(arr):
    """
    swap and then flatten axes 0 and 1
    """
    if arr is None:
        return arr
    s = arr.size()
    return arr.transpose(0, 1).reshape(s[0] * s[1], *s[2:])


class ExperienceBuffer(Dataset):
    def __init__(self, num_envs, horizon_length, batch_size, minibatch_size, obs_dim, act_dim, priv_dim, proprio_hist_dim, proprio_adapt, use_proprio_hist_teacher, is_rnn, seq_len, device):
        self.is_rnn = is_rnn
        self.proprio_adapt = proprio_adapt
        self.use_proprio_hist_teacher = use_proprio_hist_teacher
        self.seq_len = seq_len
        self.device = device
        self.num_envs = num_envs
        self.transitions_per_env = horizon_length

        self.data_dict = None
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.priv_dim = priv_dim
        self.proprio_hist_dim = proprio_hist_dim
        self.storage_dict = {
            'obses': torch.zeros((self.transitions_per_env, self.num_envs, self.obs_dim), dtype=torch.float32, device=self.device),
            'priv_info': torch.zeros((self.transitions_per_env, self.num_envs, self.priv_dim), dtype=torch.float32, device=self.device),
            'proprio_hist': torch.zeros((self.transitions_per_env, self.num_envs, *self.proprio_hist_dim), dtype=torch.float32, device=self.device),
            'rewards': torch.zeros((self.transitions_per_env, self.num_envs, 1), dtype=torch.float32, device=self.device),
            'values': torch.zeros((self.transitions_per_env, self.num_envs,  1), dtype=torch.float32, device=self.device),
            'neglogpacs': torch.zeros((self.transitions_per_env, self.num_envs), dtype=torch.float32, device=self.device),
            'dones': torch.zeros((self.transitions_per_env, self.num_envs), dtype=torch.uint8, device=self.device),
            'actions': torch.zeros((self.transitions_per_env, self.num_envs, self.act_dim), dtype=torch.float32, device=self.device),
            'mus': torch.zeros((self.transitions_per_env, self.num_envs, self.act_dim), dtype=torch.float32, device=self.device),
            'sigmas': torch.zeros((self.transitions_per_env, self.num_envs, self.act_dim), dtype=torch.float32, device=self.device),
            'returns': torch.zeros((self.transitions_per_env, self.num_envs,  1), dtype=torch.float32, device=self.device),
        }

        self.batch_size = batch_size
        self.minibatch_size = minibatch_size
        self.length = self.batch_size // self.minibatch_size
        self.num_games_batch = self.minibatch_size // self.seq_len

        self.special_names = ['rnn_states']

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self.is_rnn:
            sample = self._get_item_rnn(idx)
        else:
            sample = self._get_item(idx)
        return sample

    def _get_item_rnn(self, idx):
        gstart = idx * self.num_games_batch
        gend = (idx + 1) * self.num_games_batch
        start = gstart * self.seq_len
        end = gend * self.seq_len
        self.last_range = (start, end)   
        input_dict = {}
        for k,v in self.data_dict.items():
            if k not in self.special_names:
                if isinstance(v, dict):
                    v_dict = {kd:vd[start:end] for kd, vd in v.items()}
                    input_dict[k] = v_dict
                else:
                    if v is not None:
                        input_dict[k] = v[start:end]
                    else:
                        input_dict[k] = None
        
        rnn_states = self.data_dict['rnn_states']
        input_dict['rnn_states'] = [s[:, gstart:gend, :].contiguous() for s in rnn_states]
        
        #! Added condition
        if not (self.proprio_adapt or self.use_proprio_hist_teacher):
            input_dict['proprio_hist'] = None
        else:
            input_dict['proprio_hist'] = self.data_dict['proprio_hist'][start:end]

        # print(f"input_dict['proprio_hist'] = {input_dict['proprio_hist']}")

        return input_dict['values'], input_dict['neglogpacs'], input_dict['advantages'], input_dict['mus'], \
            input_dict['sigmas'], input_dict['returns'], input_dict['actions'], \
            input_dict['obses'], input_dict['priv_info'], input_dict['proprio_hist'], input_dict['dones'], input_dict['rnn_states']
    
    def _get_item(self, idx):
        start = idx * self.minibatch_size
        end = (idx + 1) * self.minibatch_size
        self.last_range = (start, end)
        input_dict = {}
        for k, v in self.data_dict.items():
            if k not in self.special_names and v is not None:
                if type(v) is dict:
                    v_dict = {kd: vd[start:end] for kd, vd in v.items()}
                    input_dict[k] = v_dict
                else:
                    input_dict[k] = v[start:end]

        input_dict['rnn_states'] = None
          #! Added condition
        if not (self.proprio_adapt or self.use_proprio_hist_teacher):
            input_dict['proprio_hist'] = None
        else:
            input_dict['proprio_hist'] = self.data_dict['proprio_hist'][start:end]
        return input_dict['values'], input_dict['neglogpacs'], input_dict['advantages'], input_dict['mus'], \
            input_dict['sigmas'], input_dict['returns'], input_dict['actions'], \
            input_dict['obses'], input_dict['priv_info'], input_dict['proprio_hist'], input_dict['dones'], input_dict['rnn_states']

    def update_mu_sigma(self, mu, sigma):
        start = self.last_range[0]
        end = self.last_range[1]
        self.data_dict['mus'][start:end] = mu
        self.data_dict['sigmas'][start:end] = sigma

    def update_data(self, name, index, val):
        if type(val) is dict:
            for k, v in val.items():
                self.storage_dict[name][k][index,:] = v
        else:
            self.storage_dict[name][index,:] = val

    def computer_return(self, last_values, gamma, tau):
        last_gae_lam = 0
        mb_advs = torch.zeros_like(self.storage_dict['rewards'])
        for t in reversed(range(self.transitions_per_env)):
            if t == self.transitions_per_env - 1:
                next_values = last_values
            else:
                next_values = self.storage_dict['values'][t + 1]
            next_nonterminal = 1.0 - self.storage_dict['dones'].float()[t]
            next_nonterminal = next_nonterminal.unsqueeze(1)
            delta = self.storage_dict['rewards'][t] + gamma * next_values * next_nonterminal - self.storage_dict['values'][t]
            mb_advs[t] = last_gae_lam = delta + gamma * tau * next_nonterminal * last_gae_lam
            self.storage_dict['returns'][t, :] = mb_advs[t] + self.storage_dict['values'][t]

    def prepare_training(self):
        self.data_dict = {}
        for k, v in self.storage_dict.items():
            self.data_dict[k] = transform_op(v)
        advantages = self.data_dict['returns'] - self.data_dict['values']
        self.data_dict['advantages'] = ((advantages - advantages.mean()) / (advantages.std() + 1e-8)).squeeze(1)
        return self.data_dict

class Storage:
    def __init__(self, num_envs, num_transitions_per_env, obs_dim, state_dim, priv_info_dim, proprio_hist_dim, action_dim, latent_dim, device):
        self.device = device
        self.obs = torch.zeros(num_transitions_per_env, num_envs, *obs_dim).to(self.device)
        self.priv_info = torch.zeros(num_transitions_per_env, num_envs, *priv_info_dim).to(self.device)
        self.states = torch.zeros(num_transitions_per_env, num_envs, *state_dim).to(self.device)
        self.proprio_hist = torch.zeros(num_transitions_per_env, num_envs, *proprio_hist_dim).to(self.device)
        self.expert_action = torch.zeros(num_transitions_per_env, num_envs, *action_dim).to(self.device)
        self.expert_latent = torch.zeros(num_transitions_per_env, num_envs, *latent_dim).to(self.device)

        self.num_envs = num_envs
        self.num_transitions_per_env = num_transitions_per_env
        self.step = 0

    def add_obs(self, obs, state, priv_info, proprio_hist, expert_action, expert_latent):
        if self.step >= self.num_transitions_per_env:
            raise AssertionError("Rollout buffer overflow")
        self.obs[self.step].copy_(obs)
        if state is not None:
            self.states[self.step].copy_(state) 
        self.priv_info[self.step].copy_(priv_info)
        self.proprio_hist[self.step].copy_(proprio_hist)
        self.expert_action[self.step].copy_(expert_action)
        self.expert_latent[self.step].copy_(expert_latent)
        self.step += 1

    def clear(self):
        self.step = 0

    def mini_batch_generator_shuffle(self, num_mini_batches):
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches

        for indices in BatchSampler(SubsetRandomSampler(range(batch_size)), mini_batch_size, drop_last=True):
            obs_batch = self.obs.view(-1, *self.obs.size()[2:])[indices]
            states_batch = self.obs.view(-1, *self.states.size()[2:])[indices]
            priv_info_batch = self.priv_info.view(-1, *self.priv_info.size()[2:])[[indices]]
            proprio_hist_batch = self.proprio_hist.view(-1, *self.proprio_hist.size()[2:])[[indices]]
            expert_action_batch = self.expert_action.view(-1, *self.expert_action.size()[2:])[indices]
            expert_latent_batch = self.expert_latent.view(-1, *self.expert_latent.size()[2:])[indices]

            yield obs_batch, states_batch, priv_info_batch, proprio_hist_batch, expert_action_batch, expert_latent_batch

    def mini_batch_generator_inorder(self, num_mini_batches):
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches

        for batch_id in range(num_mini_batches):
            obs_batch = self.obs.view(-1, *self.obs.size()[2:])[batch_id*mini_batch_size:(batch_id+1)*mini_batch_size]
            states_batch = self.states.view(-1, *self.states.size()[2:])[batch_id*mini_batch_size:(batch_id+1)*mini_batch_size]
            priv_info_batch = self.priv_info.view(-1, *self.priv_info.size()[2:])[batch_id*mini_batch_size:(batch_id+1)*mini_batch_size]
            proprio_hist_batch = self.proprio_hist.view(-1, *self.proprio_hist.size()[2:])[batch_id*mini_batch_size:(batch_id+1)*mini_batch_size]
            expert_action_batch = self.expert_action.view(-1, *self.expert_action.size()[2:])[batch_id*mini_batch_size:(batch_id+1)*mini_batch_size]
            expert_latent_batch = self.expert_latent.view(-1, *self.expert_latent.size()[2:])[batch_id*mini_batch_size:(batch_id+1)*mini_batch_size]
            
            yield obs_batch, states_batch, priv_info_batch, proprio_hist_batch, expert_action_batch, expert_latent_batch