# Text2Touch: Tactile In-Hand Manipulation with LLM-Designed Reward Functions

<div align="center">

[[Website]](https://hpfield.github.io/text2touch-website/)
[[arXiv]](https://arxiv.org/abs/2509.07445)

[![Python Version](https://img.shields.io/badge/Python-3.8-blue.svg)]
[<img src="https://img.shields.io/badge/Framework-PyTorch-red.svg"/>](https://pytorch.org/)
______________________________________________________________________

![splash](https://hpfield.github.io/text2touch-website/assets/images/text2touchv3.png)


</div>

 Large language models (LLMs) are begining to automate reward design for dexterous manipulation. However, no prior work has considered tactile sensing, which is known to be critical for human-like dexterity. We present Text2Touch, bringing LLM-crafted rewards to the challenging task of multi-axis in-hand object rotation with real-world vision based tactile sensing in palm-up and palm-down configurations. Our prompt engineering strategy scales to over 70 environment variables, and sim-to-real distillation enables successful policy transfer to a tactile-enabled fully actuated four-fingered dexterous robot hand. Text2Touch significantly outperforms a carefully tuned human-engineered baseline, demonstrating superior rotation speed and stability while relying on reward functions that are an order of magnitude shorter and simpler. These results illustrate how LLM-designed rewards can significantly reduce the time from concept to deployable dexterous tactile skills, supporting more rapid and scalable multimodal robot learning.

# Installation
Text2Touch requires Python 3.8. We have tested on Ubuntu 22.04.

1. Create a new conda environment with:
```
conda create -n text2touch python=3.8
conda activate text2touch
```
2. Install IsaacGym (tested with `Preview Release 4/4`). Follow the [instruction](https://developer.nvidia.com/isaac-gym) to download the package.

```	
tar -xvf IsaacGym_Preview_4_Package.tar.gz
cd isaacgym/python
pip install -e .
(test installation) python examples/joint_monkey.py
```

3. Install Text2Touch
```
git clone PUT FINAL URL HERE
cd Text2Touch; pip install -e .
cd isaacgymenvs; pip install -e .
cd ../rl_games; pip install -e .
cd ../allegro_gym; pip install -e .
```

4. Text2Touch currently supports API keys for openai, anthropic, groq, deepseek, mistral, meta, deepinfra, deepseek-api. You can place your key into `text2touch/cfg/config.yaml`.

5. Update packages
```
pip install numpy==1.22.0
pip install ollama
sudo apt install gpustat
```

# Getting Started

Navigate to the `text2touch` directory and run:
```
python text2touch.py env={environment} iteration={num_iterations} sample={num_samples}
```
- `{environment}` is the task to perform. Options are listed in `text2touch/cfg/env`.
- `{num_samples}` is the number of reward samples to generate per iteration. Default value is `8`.
- `{num_iterations}` is the number of reward generation iterations to run. Default value is `5`.

Each run will create a timestamp folder in `text2touch/outputs` that saves the Text2Touch log as well as all intermediate reward functions and associated policies.

# Running subsequent full training and sim2real training
1. Copy the contents of your best performing generated env into `allegro_gym/smg_gym/tasks/gaiting/allegro_gaitinggpt.py`
2. Run `sh allegro_gym/smg_gym/scripts/training_script_gpt_s1.sh` to run full stage 1 training and then `sh allegro_gym/smg_gym/scripts/run_ppo_adapt_eval_s1.sh` for evaluation.
3. Run `sh allegro_gym/smg_gym/scripts/run_ppo_adapt_training_s2.sh` to run stage 2 model distillation to real-world observations and then `sh allegro_gym/smg_gym/scripts/run_ppo_adapt_eval_s2.sh` for evaluation.


# Acknowledgement
We thank the following open-sourced projects:
- Our base reward function generation code is from [Eureka](https://github.com/eureka-research/Eureka)
- Our in-hand manipulation environment and sim2real code is from [AnyRotate](https://maxyang27896.github.io/anyrotate/)

# License
This codebase is released under [MIT License](LICENSE).

# Citation
If you find our work useful, please consider citing us!

```bibtex
@InProceedings{pmlr-v305-field25a,
  title = 	 {Text2Touch: Tactile In-Hand Manipulation with LLM-Designed Reward Functions},
  author =       {Field, Harrison and Yang, Max and Lin, Yijiong and Psomopoulou, Efi and Barton, David A.W. and Lepora, Nathan F.},
  booktitle = 	 {Proceedings of The 9th Conference on Robot Learning},
  pages = 	 {2847--2887},
  year = 	 {2025},
  editor = 	 {Lim, Joseph and Song, Shuran and Park, Hae-Won},
  volume = 	 {305},
  series = 	 {Proceedings of Machine Learning Research},
  month = 	 {27--30 Sep},
  publisher =    {PMLR},
  pdf = 	 {https://raw.githubusercontent.com/mlresearch/v305/main/assets/field25a/field25a.pdf},
  url = 	 {https://proceedings.mlr.press/v305/field25a.html},
  abstract = 	 {Large language models (LLMs) are beginning to automate reward design for dexterous manipulation. However, no prior work has considered tactile sensing, which is known to be critical for human-like dexterity. We present Text2Touch, bringing LLM-crafted rewards to the challenging task of multi-axis in-hand object rotation with real-world vision based tactile sensing in palm-up and palm-down configurations. Our prompt engineering strategy scales to over 70 environment variables, and sim-to-real distillation enables successful policy transfer to a tactile-enabled fully actuated four-fingered dexterous robot hand. Text2Touch significantly outperforms a carefully tuned human-engineered baseline, demonstrating superior rotation speed and stability while relying on reward functions that are an order of magnitude shorter and simpler. These results illustrate how LLM-designed rewards can significantly reduce the time from concept to deployable dexterous tactile skills, supporting more rapid and scalable multimodal robot learning.}
}

```

