import os
import numpy as np
import isaacgym
import onnx
import onnxruntime as ort
from omegaconf import OmegaConf
import torch

from rl_games.torch_runner import Runner
import rl_games.algos_torch.flatten as flatten
from rl_games.common import env_configurations, vecenv

from isaacgymenvs.utils.utils import set_np_formatting, set_seed
from isaacgymenvs.utils.rlgames_utils import RLGPUEnv, RLGPUAlgoObserver
from isaacgymenvs.utils.reformat import omegaconf_to_dict, print_dict

from smg_gym.utils.rlgames_utils import get_rlgames_env_creator, rescale_actions

from hydra.utils import to_absolute_path


saved_model_path = os.path.join(os.path.dirname(__file__), 'runs/allegro/two_bad_contact_two_tip_contact_grasp/bad_contacts_0_augment_10_5')
onnx_path = os.path.join(
    saved_model_path, 'nn', 'allegro_gaiting.onnx'
)

onnx_model = onnx.load(onnx_path)

# Check that the model is well formed
onnx.checker.check_model(onnx_model)

ort_model = ort.InferenceSession(onnx_path)

# Load RL agent
config_name = os.path.join(
    saved_model_path,
    'config.yaml'
)
cfg = OmegaConf.load(
    config_name
)
if cfg.checkpoint:
    cfg.checkpoint = to_absolute_path(cfg.checkpoint)
cfg_dict = omegaconf_to_dict(cfg)

create_rlgpu_env = get_rlgames_env_creator(
    omegaconf_to_dict(cfg.task),
    cfg.task_name,
    cfg.sim_device,
    cfg.rl_device,
    cfg.graphics_device_id,
    cfg.headless,
    multi_gpu=cfg.multi_gpu,
)

# register the rl-games adapter to use inside the runner
vecenv.register('RLGPU',
                lambda config_name, num_actors, **kwargs: RLGPUEnv(config_name, num_actors, **kwargs))
env_configurations.register('rlgpu', {
    'vecenv_type': 'RLGPU',
    'env_creator': lambda **kwargs: create_rlgpu_env(**kwargs),
})

rlg_config_dict = omegaconf_to_dict(cfg.train)
runner = Runner(RLGPUAlgoObserver())
runner.load(rlg_config_dict)
agent = runner.create_player()
agent.restore(os.path.join(
    saved_model_path, 'nn', 'allegro_gaiting.pth'
))

outputs = ort_model.run(
    None,
    {"obs": np.zeros((1, 165)).astype(np.float32)},
)

inputs = {
    'obs' : torch.zeros((1,) + agent.obs_shape).to(agent.device),
    'rnn_states' : agent.states,
}
inputs['obs'] = agent.model.norm_obs(inputs['obs'])
agent_output = agent.model.a2c_network(inputs)

print(outputs[0])
print(agent_output[0])

current_action = agent_output[0]
print(rescale_actions(agent.actions_low, agent.actions_high, torch.clamp(current_action, -1.0, 1.0)))

obs = torch.zeros((1, 165)).to(device='cuda:0')
print(agent.get_action(obs, is_deterministic=True))
# print(agent.clip_actions)
# print(agent.actions_low)
# print(agent.actions_high)