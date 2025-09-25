# --------------------------------------------------------
# In-Hand Object Rotation via Rapid Motor Adaptation
# https://arxiv.org/abs/2210.04887
# Copyright (c) 2022 Haozhi Qi
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl_games.common.layers.recurrent import  GRUWithDones, LSTMWithDones


class MLP(nn.Module):
    def __init__(self, units, input_size):
        super(MLP, self).__init__()
        layers = []
        for output_size in units:
            layers.append(nn.Linear(input_size, output_size))
            layers.append(nn.ELU())
            input_size = output_size
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)

#! For history length >30
# class ProprioAdaptTConv(nn.Module):
#     def __init__(self, hist_dims, hidden_units, output_size):
#         super(ProprioAdaptTConv, self).__init__()
#         self.channel_transform = nn.Sequential(
#             nn.Linear(hist_dims, hidden_units),
#             nn.ReLU(inplace=True),
#             nn.Linear(hidden_units, hidden_units),
#             nn.ReLU(inplace=True),
#         )
#         # Calculate number of layers based on input length
#         base_length = 30  # Base history length
#         base_layers = 3
#         num_layers = base_layers + (hist_dims+1 - base_length) // 30

#         # Initialize lists for kernel sizes and strides
#         kernel_sizes = []
#         strides = []

#         # Base kernel size and stride
#         base_kernel_size = 9
#         base_stride = 2

#         for i in range(num_layers):
#             # Scale kernel size
#             kernel_size = max(3, base_kernel_size - i * 2)
#             kernel_sizes.append(kernel_size)
#             # Set stride
#             stride = 2 if i == 0 else 1
#             strides.append(stride)

#         # Build convolutional layers
#         conv_layers = []
#         for k, s in zip(kernel_sizes, strides):
#             conv_layers.append(nn.Conv1d(hidden_units, hidden_units, kernel_size=k, stride=s))
#             conv_layers.append(nn.ReLU(inplace=True))

#         # Adaptive pooling
#         adaptive_pool_output_size = max(1, hist_dims+1 // 10)
#         conv_layers.append(nn.AdaptiveAvgPool1d(output_size=adaptive_pool_output_size))

#         self.temporal_aggregation = nn.Sequential(*conv_layers)
#         self.low_dim_proj = nn.Linear(hidden_units * adaptive_pool_output_size, output_size)
      
#     def forward(self, x):
#         x = self.channel_transform(x)
#         x = x.permute(0, 2, 1)
#         x = self.temporal_aggregation(x)
#         x = self.low_dim_proj(x.flatten(1))
#         return x



#! Working with history length of 60 but same output size
class ProprioAdaptTConv(nn.Module):
    def __init__(self, hist_dims, hidden_units, output_size):
        super(ProprioAdaptTConv, self).__init__()
        self.channel_transform = nn.Sequential(
            nn.Linear(hist_dims, hidden_units),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_units, hidden_units),
            nn.ReLU(inplace=True),
        )
        self.temporal_aggregation = nn.Sequential(
            nn.Conv1d(hidden_units, hidden_units, kernel_size=9, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_units, hidden_units, kernel_size=5, stride=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden_units, hidden_units, kernel_size=5, stride=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(output_size=3)  # Ensures fixed output size
        )
        self.low_dim_proj = nn.Linear(hidden_units * 3, output_size)

    def forward(self, x):
        x = self.channel_transform(x)
        x = x.permute(0, 2, 1)
        x = self.temporal_aggregation(x)
        x = self.low_dim_proj(x.flatten(1))
        return x


#! Working pre-changing history length
# # Hist: 30 kernal = 9, 5, 5 stride = 2, 1, 1 linear = 3
# # Hist: 20 kernal = 7, 3, 3 stride = 2, 1, 1 linear = 3
# # Hist: 10 kernal = 5, 3, 3 stride = 1, 1, 1 linear = 2
# class ProprioAdaptTConv(nn.Module):
#     def __init__(self, hist_dims, hidden_units, output_size):
#         print('\n\n')
#         print(f'hist_dims: {hist_dims}')
#         print(f'hidden_units: {hidden_units}')
#         print(f'output_size: {output_size}')
#         print('\n\n')
#         super(ProprioAdaptTConv, self).__init__()
#         self.channel_transform = nn.Sequential(
#             nn.Linear(hist_dims, hidden_units),
#             nn.ReLU(inplace=True),
#             nn.Linear(hidden_units, hidden_units),
#             nn.ReLU(inplace=True),
#         )
#         self.temporal_aggregation = nn.Sequential(
#             nn.Conv1d(hidden_units, hidden_units, (9,), stride=(2,)),
#             nn.ReLU(inplace=True),
#             nn.Conv1d(hidden_units, hidden_units, (5,), stride=(1,)),
#             nn.ReLU(inplace=True),
#             nn.Conv1d(hidden_units, hidden_units, (5,), stride=(1,)),
#             nn.ReLU(inplace=True),
#         )
#         self.low_dim_proj = nn.Linear(hidden_units * 3, output_size)

#     def forward(self, x):
#         x = self.channel_transform(x)  # (N, temporal_channel_in, obs_size) = (N, 30, 92)
#         x = x.permute((0, 2, 1))  # (N, obs_size, temporal_channel_in) = (N, 92, 30)
#         x = self.temporal_aggregation(x)  # (N, obs_size, temporal_channel_out) = (N, 92, 3)
#         x = self.low_dim_proj(x.flatten(1))
#         return x
    
    # def forward(self, x):
    #     print("Shape before channel_transform:", x.shape)
    #     x = self.channel_transform(x)
    #     print("Shape after channel_transform:", x.shape)
    #     x = x.permute((0, 2, 1))
    #     print("Shape after permute:", x.shape)
    #     x = self.temporal_aggregation(x)
    #     print("Shape after temporal_aggregation:", x.shape)
    #     x = self.low_dim_proj(x.flatten(1))
    #     print("Shape after low_dim_proj:", x.shape)
    #     return x

    
class PolicyMLP(nn.Module):
    def __init__(self, units, input_size, action_size, value_network=False):
        print('\n\nPolicyMLP inputs:\n')
        print(f'Units: {units}')
        print(f'Input size: {input_size}')
        print(f'Action size: {action_size}')
        print(f'Value network: {value_network}')
        print('\n\n')
        super(PolicyMLP, self).__init__()
        self.value_network = value_network
        self.actor_mlp = MLP(units=units, input_size=input_size)
        self.value = torch.nn.Linear(units[-1], 1)
        self.mu = torch.nn.Linear(units[-1], action_size)
        self.sigma = nn.Parameter(torch.zeros(action_size, requires_grad=True, dtype=torch.float32), requires_grad=True)

    def forward(self, x):
        x = self.actor_mlp(x)
        if self.value_network:
            value = self.value(x)
        else:
            value = None
        mu = self.mu(x)
        # mu = torch.tanh(mu)
        sigma = self.sigma
        return mu, sigma, value
    
class NatureCNN(nn.Module):
    """
    CNN from DQN nature paper:
        Mnih, Volodymyr, et al.
        "Human-level control through deep reinforcement learning."
        Nature 518.7540 (2015): 529-533.

    :param img_space:
    :param features_dim: Number of features extracted.
        This corresponds to the number of unit for the last layer.
    """

    def __init__(self, img_space, features_dim: int = 128):
        super(NatureCNN, self).__init__()
        # We assume CxHxW images (channels first)
        # Re-ordering will be done by pre-preprocessing or wrapper
        n_input_channels = img_space[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with torch.no_grad():
            n_flatten = self.cnn(torch.as_tensor(torch.randn(*img_space)[None]).float()).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # return self.cnn(observations)
        return self.linear(self.cnn(observations))
    
# class ActorCritic(nn.Module):
#     def __init__(self, kwargs):
#         nn.Module.__init__(self)
#         actions_num = kwargs.pop('actions_num')
#         obs_input_shape = kwargs.pop('obs_input_shape')
#         state_input_shape = kwargs.get('state_input_shape', (0,))
#         self.units = kwargs.pop('actor_units')
#         self.priv_mlp = kwargs.pop('priv_mlp_units')
#         obs_mlp_input_shape = obs_input_shape[0]
#         state_mlp_input_shape = state_input_shape[0] if state_input_shape[0] else obs_mlp_input_shape

#         if obs_mlp_input_shape == state_mlp_input_shape:
#             self.policy_input_matched = True
#         else:
#             self.policy_input_matched = False

#         out_size = self.units[-1]
#         self.priv_info = kwargs['priv_info']
#         self.priv_info_stage2 = kwargs['proprio_adapt']
#         self.trainable_modules = kwargs.get('trainable_modules', None)
#         if self.priv_info:
#             obs_mlp_input_shape += self.priv_mlp[-1]
#             self.base_encoder = MLP(units=self.priv_mlp, input_size=kwargs['priv_info_dim'])

#             if self.priv_info_stage2:
#                 state_mlp_input_shape += self.priv_mlp[-1]
#                 if self.trainable_modules == 'prioprio_adapt' or self.trainable_modules == 'prioprio_adapt_policy':
#                     self.student_encoder = ProprioAdaptTConv(hist_dims=kwargs['proprio_hist_dim'][1], #! this to base encoder
#                                                         hidden_units=kwargs['proprio_hist_dim'][1],
#                                                         output_size=kwargs['priv_info_embed_dim'])
#                     self.actor_policy_student = PolicyMLP(units=self.units, input_size=obs_mlp_input_shape, action_size=actions_num, value_network=True)
#                 # elif self.trainable_modules == 'student_policy':
#                 #     self.student_encoder = ProprioAdaptTConv(hist_dims=kwargs['proprio_hist_dim'][1],
#                 #                                         hidden_units=kwargs['proprio_hist_dim'][1],
#                 #                                         output_size=kwargs['priv_info_embed_dim'])
#                 #     self.actor_policy_student = PolicyMLP(units=self.units, input_size=state_mlp_input_shape, action_size=actions_num, value_network=True)
#                 else:
#                     self.student_encoder = MLP(units=self.priv_mlp, input_size=kwargs['priv_info_dim'])
#                     self.actor_policy_student = PolicyMLP(units=self.units, input_size=state_mlp_input_shape, action_size=actions_num, value_network=True)

#         self.actor_policy = PolicyMLP(units=self.units, input_size=obs_mlp_input_shape, action_size=actions_num, value_network=True)
        
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d):
#                 fan_out = m.kernel_size[0] * m.out_channels
#                 m.weight.data.normal_(mean=0.0, std=np.sqrt(2.0 / fan_out))
#                 if getattr(m, 'bias', None) is not None:
#                     torch.nn.init.zeros_(m.bias)
#             if isinstance(m, nn.Linear):
#                 if getattr(m, 'bias', None) is not None:
#                     torch.nn.init.zeros_(m.bias)
#         nn.init.constant_(self.actor_policy.sigma, 0)
#         if self.priv_info_stage2:
#             nn.init.constant_(self.actor_policy_student.sigma, 0)

#     @torch.no_grad()
#     def act(self, obs_dict):
#         # used specifically to collection samples during training
#         # it contains exploration so needs to sample from distribution
#         mu, _, logstd, value, _, _, _ = self._actor_critic(obs_dict)
#         sigma = torch.exp(logstd)
#         distr = torch.distributions.Normal(mu, sigma)
#         selected_action = distr.sample()
#         result = {
#             'neglogpacs': -distr.log_prob(selected_action).sum(1), # self.neglogp(selected_action, mu, sigma, logstd),
#             'values': value,
#             'actions': selected_action,
#             # 'actions': mu.detach(),
#             'mus': mu,
#             'sigmas': sigma,
#         }
#         return result

#     @torch.no_grad()
#     def act_inference(self, obs_dict):
#         # used for testing
#         mu, _, logstd, value, _, _, states = self._actor_critic(obs_dict)
#         return mu, states

#     def _actor_critic(self, obs_dict):
#         obs = obs_dict['obs'] if 'obs' in obs_dict else None
#         state = obs_dict['states'] if 'states' in obs_dict else None
#         extrin, extrin_gt = None, None

#         if self.priv_info:
#             if self.priv_info_stage2:
#                 # Training the adapt_tconv module, where policy_in could be obs or state
#                 if self.trainable_modules == 'prioprio_adapt' or self.trainable_modules == 'prioprio_adapt_policy':
#                     extrin = self.student_encoder(obs_dict['proprio_hist'])
#                     extrin_gt = self.base_encoder(obs_dict['priv_info']) if 'priv_info' in obs_dict else extrin
#                     extrin = torch.tanh(extrin)
#                     extrin_gt = torch.tanh(extrin_gt)
#                     obs_in = torch.cat([obs, extrin_gt], dim=-1)
#                     state_in = torch.cat([state, extrin], dim=-1) if state is not None else torch.cat([obs, extrin], dim=-1)
#                 # Training the adapt tconv module and student policy 
#                 # elif self.trainable_modules == 'student_policy':
#                 #     extrin = self.student_encoder(obs_dict['proprio_hist'])
#                 #     extrin_gt = self.base_encoder(obs_dict['priv_info']) if 'priv_info' in obs_dict else extrin
#                 #     extrin = torch.tanh(extrin)
#                 #     extrin_gt = torch.tanh(extrin_gt)
#                 #     state_in = torch.cat([state, extrin], dim=-1)
#                 #     obs_in = torch.cat([obs, extrin_gt], dim=-1) if obs is not None else None
#                 # Training the student policy where the extrin could be from env mlp or adapt_tconv
#                 else:
#                     extrin = self.student_encoder(obs_dict['priv_info']) if 'priv_info' in obs_dict else self.student_encoder(obs_dict['proprio_hist'])
#                     extrin_gt = self.base_encoder(obs_dict['priv_info']) if 'priv_info' in obs_dict else self.base_encoder(obs_dict['proprio_hist'])
#                     extrin = torch.tanh(extrin)
#                     extrin_gt = torch.tanh(extrin_gt)
#                     state_in = torch.cat([state, extrin], dim=-1) 
#                     obs_in = torch.cat([obs, extrin_gt], dim=-1) if obs is not None else None
#             else:
#                 extrin = self.base_encoder(obs_dict['priv_info'])
#                 extrin = torch.tanh(extrin)
#                 obs_in = torch.cat([obs, extrin], dim=-1)
#         else:
#             obs_in = obs

#         # Run actor and student when running ppo_adapt (self.priv_info_stage2)
#         if self.priv_info_stage2:
#             if obs is not None:
#                 mu_target, _, _ = self.actor_policy(obs_in)
#             else:
#                 mu_target = None
#             mu, sigma, value  = self.actor_policy_student(state_in)
#         else:
#             mu, sigma, value = self.actor_policy(obs_in)
#             mu_target = None

#         return mu, mu_target, mu * 0 + sigma, value, extrin, extrin_gt, None

#     def forward(self, input_dict):
#         prev_actions = input_dict.get('prev_actions', None)
#         rst = self._actor_critic(input_dict)
#         mu, _, logstd, value, extrin, extrin_gt, _ = rst
#         sigma = torch.exp(logstd)
#         distr = torch.distributions.Normal(mu, sigma)
#         entropy = distr.entropy().sum(dim=-1)
#         prev_neglogp = -distr.log_prob(prev_actions).sum(1)
#         result = {
#             'prev_neglogp': torch.squeeze(prev_neglogp),
#             'values': value,
#             'entropy': entropy,
#             'mus': mu,
#             'sigmas': sigma,
#             'extrin': extrin,
#             'extrin_gt': extrin_gt,
#         }
#         return result
    
#     def copy_student_policy(self):
#         if not self.priv_info_stage2:
#             raise ValueError("Student policy is only trainable in stage 2 training.")
#         else:
#             if (type(self.actor_policy_student) == type(self.actor_policy)) and self.policy_input_matched:
#                 self.actor_policy_student.load_state_dict(self.actor_policy.state_dict())
#                 print('Same type detected, copying teacher policy to student policy')
#             if type(self.student_encoder) == type(self.base_encoder):
#                 self.student_encoder.load_state_dict(self.base_encoder.state_dict())
#                 print('Same type detected, copying teacher encoder to student encoder')

class ActorCritic(nn.Module):
    def __init__(self, kwargs):
        nn.Module.__init__(self)
        actions_num = kwargs.pop('actions_num')
        obs_input_shape = kwargs.pop('obs_input_shape')
        state_input_shape = kwargs.get('state_input_shape', (0,))
        self.units = kwargs.pop('actor_units')
        self.priv_mlp = kwargs.pop('priv_mlp_units')
        obs_mlp_input_shape = obs_input_shape[0]
        state_mlp_input_shape = state_input_shape[0] if state_input_shape[0] else obs_mlp_input_shape

        if obs_mlp_input_shape == state_mlp_input_shape:
            self.policy_input_matched = True
        else:
            self.policy_input_matched = False

        out_size = self.units[-1]
        self.priv_info = kwargs['priv_info']
        self.priv_info_stage2 = kwargs['proprio_adapt']
        self.trainable_modules = kwargs.get('trainable_modules', False)

        # New: Add ProprioAdaptTConv for the teacher
        self.use_proprio_hist = kwargs.get('use_proprio_hist_teacher')
        if self.use_proprio_hist:
            # print(f'Hopefully history obs length: {v}')
            self.proprio_encoder = ProprioAdaptTConv(
                hist_dims=kwargs['proprio_hist_dim'][1],
                hidden_units=kwargs['proprio_hist_dim'][1],
                output_size=kwargs['priv_info_embed_dim']
            )
            obs_mlp_input_shape += kwargs['priv_info_embed_dim']

        if self.priv_info:
            obs_mlp_input_shape += self.priv_mlp[-1]
            self.base_encoder = MLP(units=self.priv_mlp, input_size=kwargs['priv_info_dim'])

            if self.priv_info_stage2:
                state_mlp_input_shape += self.priv_mlp[-1]
                if self.trainable_modules == 'prioprio_adapt' or self.trainable_modules == 'prioprio_adapt_policy':
                    self.student_encoder = ProprioAdaptTConv(hist_dims=kwargs['proprio_hist_dim'][1], #! this to base encoder
                                                        hidden_units=kwargs['proprio_hist_dim'][1],
                                                        output_size=kwargs['priv_info_embed_dim'])
                    self.actor_policy_student = PolicyMLP(units=self.units, input_size=obs_mlp_input_shape, action_size=actions_num, value_network=True)
                # elif self.trainable_modules == 'student_policy':
                #     self.student_encoder = ProprioAdaptTConv(hist_dims=kwargs['proprio_hist_dim'][1],
                #                                         hidden_units=kwargs['proprio_hist_dim'][1],
                #                                         output_size=kwargs['priv_info_embed_dim'])
                #     self.actor_policy_student = PolicyMLP(units=self.units, input_size=state_mlp_input_shape, action_size=actions_num, value_network=True)
                else:
                    self.student_encoder = MLP(units=self.priv_mlp, input_size=kwargs['priv_info_dim'])
                    self.actor_policy_student = PolicyMLP(units=self.units, input_size=state_mlp_input_shape, action_size=actions_num, value_network=True)

        self.actor_policy = PolicyMLP(units=self.units, input_size=obs_mlp_input_shape, action_size=actions_num, value_network=True)
        
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d):
                fan_out = m.kernel_size[0] * m.out_channels
                m.weight.data.normal_(mean=0.0, std=np.sqrt(2.0 / fan_out))
                if getattr(m, 'bias', None) is not None:
                    torch.nn.init.zeros_(m.bias)
            if isinstance(m, nn.Linear):
                if getattr(m, 'bias', None) is not None:
                    torch.nn.init.zeros_(m.bias)
        nn.init.constant_(self.actor_policy.sigma, 0)
        if self.priv_info_stage2:
            nn.init.constant_(self.actor_policy_student.sigma, 0)

    @torch.no_grad()
    def act(self, obs_dict):
        # used specifically to collection samples during training
        # it contains exploration so needs to sample from distribution
        mu, _, logstd, value, _, _, _ = self._actor_critic(obs_dict)
        sigma = torch.exp(logstd)
        distr = torch.distributions.Normal(mu, sigma)
        selected_action = distr.sample()
        result = {
            'neglogpacs': -distr.log_prob(selected_action).sum(1), # self.neglogp(selected_action, mu, sigma, logstd),
            'values': value,
            'actions': selected_action,
            # 'actions': mu.detach(),
            'mus': mu,
            'sigmas': sigma,
        }
        return result

    @torch.no_grad()
    def act_inference(self, obs_dict):
        # used for testing
        mu, _, logstd, value, _, _, states = self._actor_critic(obs_dict)
        return mu, states

    def _actor_critic(self, obs_dict):
        obs = obs_dict['obs'] if 'obs' in obs_dict else None
        state = obs_dict['states'] if 'states' in obs_dict else None
        extrin, extrin_gt = None, None

        if self.priv_info:
            if self.priv_info_stage2:
                # Training the adapt_tconv module, where policy_in could be obs or state
                if self.trainable_modules == 'prioprio_adapt' or self.trainable_modules == 'prioprio_adapt_policy':
                    extrin = self.student_encoder(obs_dict['proprio_hist'])
                    extrin_gt = self.base_encoder(obs_dict['priv_info']) if 'priv_info' in obs_dict else extrin
                    extrin = torch.tanh(extrin)
                    # print(f'\n\nExtrin shape: {extrin.shape}\n\n')
                    extrin_gt = torch.tanh(extrin_gt)
                    obs_in = torch.cat([obs, extrin_gt], dim=-1)
                    state_in = torch.cat([state, extrin], dim=-1) if state is not None else torch.cat([obs, extrin], dim=-1)
                else:
                    extrin = self.student_encoder(obs_dict['priv_info']) if 'priv_info' in obs_dict else self.student_encoder(obs_dict['proprio_hist'])
                    extrin_gt = self.base_encoder(obs_dict['priv_info']) if 'priv_info' in obs_dict else self.base_encoder(obs_dict['proprio_hist'])
                    extrin = torch.tanh(extrin)
                    extrin_gt = torch.tanh(extrin_gt)
                    state_in = torch.cat([state, extrin], dim=-1) 
                    obs_in = torch.cat([obs, extrin_gt], dim=-1) if obs is not None else None
            else:
                extrin = self.base_encoder(obs_dict['priv_info'])
                extrin = torch.tanh(extrin)
                obs_in = torch.cat([obs, extrin], dim=-1)
        else:
            obs_in = obs

        if self.use_proprio_hist:
            extrin = self.proprio_encoder(obs_dict['proprio_hist'])
            extrin = torch.tanh(extrin)
            state_in = torch.cat([state, extrin], dim=-1) if state is not None else torch.cat([obs, extrin], dim=-1)
            # print(f'\n\nState_in shape: {state_in.shape}\n\n')
            mu, sigma, value  = self.actor_policy(state_in)
            mu_target = None

        if self.priv_info_stage2:
            if obs is not None:
                mu_target, _, _ = self.actor_policy(obs_in)
            else:
                mu_target = None
            mu, sigma, value  = self.actor_policy_student(state_in)
        elif not self.use_proprio_hist:
            mu, sigma, value = self.actor_policy(obs_in)
            mu_target = None
        
        # print(f'\n\nMu shape: {mu.shape}\n\n')

        return mu, mu_target, mu * 0 + sigma, value, extrin, extrin_gt, None

    def forward(self, input_dict):
        prev_actions = input_dict.get('prev_actions', None)
        rst = self._actor_critic(input_dict)
        mu, _, logstd, value, extrin, extrin_gt, _ = rst
        sigma = torch.exp(logstd)
        distr = torch.distributions.Normal(mu, sigma)
        entropy = distr.entropy().sum(dim=-1)
        prev_neglogp = -distr.log_prob(prev_actions).sum(1)
        result = {
            'prev_neglogp': torch.squeeze(prev_neglogp),
            'values': value,
            'entropy': entropy,
            'mus': mu,
            'sigmas': sigma,
            'extrin': extrin,
            'extrin_gt': extrin_gt,
        }
        return result
    
    def copy_student_policy(self):
        if not self.priv_info_stage2:
            raise ValueError("Student policy is only trainable in stage 2 training.")
        else:
            if (type(self.actor_policy_student) == type(self.actor_policy)) and self.policy_input_matched:
                self.actor_policy_student.load_state_dict(self.actor_policy.state_dict())
                print('Same type detected, copying teacher policy to student policy')
            if type(self.student_encoder) == type(self.base_encoder):
                self.student_encoder.load_state_dict(self.base_encoder.state_dict())
                print('Same type detected, copying teacher encoder to student encoder')

class ActorCriticRNN(nn.Module):
    def __init__(self, kwargs):
        nn.Module.__init__(self)
        actions_num = kwargs.pop('actions_num')
        obs_input_shape = kwargs.pop('obs_input_shape')
        self.units = kwargs.pop('actor_units')
        self.priv_mlp = kwargs.pop('priv_mlp_units')
        mlp_input_shape = obs_input_shape[0]
        self.rnn_params = kwargs.pop("rnn_params")
        self.num_seqs = kwargs.pop('num_seqs', 1)

        out_size = self.units[-1]
        self.priv_info = kwargs['priv_info']
        self.priv_info_stage2 = kwargs['proprio_adapt']
        if self.priv_info:
            mlp_input_shape += self.priv_mlp[-1]
            self.env_mlp = MLP(units=self.priv_mlp, input_size=kwargs['priv_info_dim'])

            if self.priv_info_stage2:
                self.adapt_tconv = ProprioAdaptTConv(hist_dims=kwargs['proprio_hist_dim'][1],
                                                     hidden_units=kwargs['proprio_hist_dim'][1],
                                                     output_size=kwargs['priv_info_embed_dim'])
                
        self.actor_mlp = MLP(units=self.units, input_size=mlp_input_shape)
        if self.rnn_params:
            self.rnn_name = self.rnn_params["name"]
            self.rnn_units = self.rnn_params["units"]
            self.rnn_layers = self.rnn_params["layers"]
            self.rnn_concat_input = self.rnn_params["concat_input"]

            if self.rnn_concat_input:
                rnn_in_size = out_size + obs_input_shape[0]
            else:
                rnn_in_size = out_size

            if self.rnn_name == 'lstm':
                self.rnn = LSTMWithDones(input_size=rnn_in_size, hidden_size=self.rnn_units, num_layers=self.rnn_layers)
            elif self.rnn_name == 'gru':
                self.rnn = GRUWithDones(input_size=rnn_in_size, hidden_size=self.rnn_units, num_layers=self.rnn_layers)
            else:
                msg = f"Invalid rnn layer specified. Input: {self.rnn_name} not in ['lstm', 'gru]."
                raise ValueError(msg)
            
            self.layer_norm = torch.nn.LayerNorm(self.rnn_units)
            out_size = self.rnn_units
        self.value = torch.nn.Linear(out_size, 1)
        self.mu = torch.nn.Linear(out_size, actions_num)
        self.sigma = nn.Parameter(torch.zeros(actions_num, requires_grad=True, dtype=torch.float32), requires_grad=True)

        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d):
                fan_out = m.kernel_size[0] * m.out_channels
                m.weight.data.normal_(mean=0.0, std=np.sqrt(2.0 / fan_out))
                if getattr(m, 'bias', None) is not None:
                    torch.nn.init.zeros_(m.bias)
            if isinstance(m, nn.Linear):
                if getattr(m, 'bias', None) is not None:
                    torch.nn.init.zeros_(m.bias)
        nn.init.constant_(self.sigma, 0)

    @torch.no_grad()
    def act(self, obs_dict):
        # used specifically to collection samples during training
        # it contains exploration so needs to sample from distribution
        mu, _,  logstd, value, _, _, rnn_states = self._actor_critic(obs_dict)
        sigma = torch.exp(logstd)
        distr = torch.distributions.Normal(mu, sigma)
        selected_action = distr.sample()
        result = {
            'neglogpacs': -distr.log_prob(selected_action).sum(1), # self.neglogp(selected_action, mu, sigma, logstd),
            'values': value,
            'actions': selected_action,
            'mus': mu,
            'sigmas': sigma,
            'rnn_states': rnn_states,
        }
        return result

    @torch.no_grad()
    def act_inference(self, obs_dict):
        # used for testing
        mu, _, logstd, value, _, _, states = self._actor_critic(obs_dict)
        return mu, states
    
    def get_default_rnn_state(self):
        if self.rnn_name == 'lstm':
            return (torch.zeros((self.rnn_layers, self.num_seqs, self.rnn_units)), 
                    torch.zeros((self.rnn_layers, self.num_seqs, self.rnn_units)))
        else:
            return (torch.zeros((self.rnn_layers, self.num_seqs, self.rnn_units)))        

    def _actor_critic(self, obs_dict):
        obs = obs_dict['obs']
        states = obs_dict.get('rnn_states', None)
        seq_length = obs_dict.get('seq_length', 1)
        dones = obs_dict.get('dones', None)
        bptt_len = obs_dict.get('bptt_len', 0)
        extrin, extrin_gt = None, None
        if self.priv_info:
            if self.priv_info_stage2:
                extrin = self.adapt_tconv(obs_dict['proprio_hist'])
                # during supervised training, extrin has gt label
                extrin_gt = self.env_mlp(obs_dict['priv_info']) if 'priv_info' in obs_dict else extrin
                extrin_gt = torch.tanh(extrin_gt)
                extrin = torch.tanh(extrin)
                obs = torch.cat([obs, extrin], dim=-1)
            else:
                extrin = self.env_mlp(obs_dict['priv_info'])
                extrin = torch.tanh(extrin)
                obs = torch.cat([obs, extrin], dim=-1)

        x = self.actor_mlp(obs)
        
        if self.rnn_params:
            if self.rnn_concat_input:
                out = torch.cat([x, obs_dict['obs']], dim=1)
            else:
                out = x

            batch_size = out.size()[0]
            num_seqs = batch_size // seq_length
            out = out.reshape(num_seqs, seq_length, -1)

            if len(states) == 1:
                states = states[0]

            out = out.transpose(0, 1)
            if dones is not None:
                dones = dones.reshape(num_seqs, seq_length, -1)
                dones = dones.transpose(0, 1)
            out, states = self.rnn(out, states, dones, bptt_len)
            out = out.transpose(0, 1)
            out = out.contiguous().reshape(out.size()[0] * out.size()[1], -1)

            x = self.layer_norm(out)

            if type(states) is not tuple:
                states = (states,)

        value = self.value(x)
        mu = self.mu(x)
        sigma = self.sigma
        return mu, mu, mu * 0 + sigma, value, extrin, extrin_gt, states

    def forward(self, input_dict):
        prev_actions = input_dict.get('prev_actions', None)
        rst = self._actor_critic(input_dict)
        mu, _, logstd, value, extrin, extrin_gt, rnn_states = rst
        sigma = torch.exp(logstd)
        distr = torch.distributions.Normal(mu, sigma)
        entropy = distr.entropy().sum(dim=-1)
        prev_neglogp = -distr.log_prob(prev_actions).sum(1)
        result = {
            'prev_neglogp': torch.squeeze(prev_neglogp),
            'values': value,
            'entropy': entropy,
            'mus': mu,
            'sigmas': sigma,
            'extrin': extrin,
            'extrin_gt': extrin_gt,
            'rnn_states': rnn_states,
        }
        return result
