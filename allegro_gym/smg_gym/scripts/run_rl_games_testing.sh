#!/bin/bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

cd "$SCRIPT_DIR/../rl_games_helpers" || exit 1

# Run testing
python train.py task=allegro_gaiting test=True \
task.env.num_envs=1 headless=False \
checkpoint=runs/allegro/augmented_grasp_init/good_contacts_2_hybrid_0/nn/allegro_gaiting.pth \