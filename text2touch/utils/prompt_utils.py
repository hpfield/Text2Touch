from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Tuple, List

from utils.misc import file_to_string


def detect_env_parent(env_name: str, project_root: Path) -> str:
    """Return 'isaac' or 'dexterity' based on where <env>.py lives."""
    isaac_dir = project_root / "envs" / "isaac"
    dex_dir = project_root / "envs" / "dexterity"
    if (isaac_dir / f"{env_name}.py").exists():
        return "isaac"
    if (dex_dir / f"{env_name}.py").exists():
        return "dexterity"
    raise FileNotFoundError(
        f"Could not find env file for '{env_name}'. "
        f"Searched in: {isaac_dir / (env_name + '.py')} and {dex_dir / (env_name + '.py')}"
    )


def resolve_env_files(env_name: str, project_root: Path, bonus_penalty: bool) -> Tuple[Path, Path]:
    """
    Return (task_file, obs_file) for the given env.
    Applies the bonus-penalty variant for the obs file if requested.
    """
    env_parent = detect_env_parent(env_name, project_root)
    base_dir = project_root / "envs" / env_parent

    task_file = base_dir / f"{env_name}.py"
    obs_file = base_dir / f"{env_name}_obs.py"

    if bonus_penalty:
        candidate = base_dir / f"{env_name}_obs_bp.py"
        if candidate.exists():
            obs_file = candidate
        else:
            logging.warning(
                f"bonus_penalty=True but {candidate.name} not found. Falling back to {obs_file.name}."
            )

    for p in (task_file, obs_file):
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")

    return task_file, obs_file


def load_text(path: Path) -> str:
    return file_to_string(str(path))


def select_reward_signature(cfg, prompts_dir: Path) -> str:
    """
    Pick the reward signature template path based on cfg flags,
    then return its contents as a string.
    """
    default = prompts_dir / "reward_signatures" /"reward_signature.txt"

    if cfg.bonus_penalty and cfg.modified_reward_signature:
        path = prompts_dir / "reward_signatures" / "reward_signature_re-intro.txt"
    elif (not cfg.bonus_penalty) and cfg.modified_reward_signature:
        path = prompts_dir / "reward_signatures" / "reward_signature_M_modified.txt"
        logging.info("Using modified reward signature without success bonus or fall penalty")
    else:
        path = default

    if not path.exists():
        raise FileNotFoundError(f"Reward signature template not found: {path}")
    return load_text(path)


def compose_initial_prompts(
    cfg,
    task_obs_code_string: str,
    task_description: str,
    prompts_dir: Path,
    project_root: Path,
    reward_signature_text: str,
) -> Tuple[List[dict], int, int, str, str]:
    """
    Build the initial messages array and return:
      (messages, msg_len, msg_assert, code_output_tip, execution_error_feedback)
    Handles provider-specific message shaping and loads prompt assets.
    """
    initial_system = load_text(prompts_dir / "initial_system.txt")
    code_output_tip = load_text(prompts_dir / "code_output_tip.txt")
    execution_error_feedback = load_text(prompts_dir / "execution_error_feedback.txt")
    policy_feedback = file_to_string(prompts_dir / "policy_feedback.txt")
    code_feedback = file_to_string(prompts_dir / "code_feedback.txt")

    # System prompt includes the selected reward signature
    initial_system = initial_system.format(
        task_reward_signature_string=reward_signature_text
    ) + code_output_tip

    # User prompt (human_reward vs plain)
    if cfg.human_reward:
        initial_user_tpl = load_text(prompts_dir / "initial_user.txt")
        env_parent = detect_env_parent(cfg.env.env_name.lower(), project_root)
        fitness_func_file = project_root / "envs" / env_parent / f"{cfg.env.env_name.lower()}_fitness_func.py"
        fitness_func_code_string = load_text(fitness_func_file)
        initial_user = initial_user_tpl.format(
            task_obs_code_string=task_obs_code_string,
            task_description=task_description,
            fitness_function=fitness_func_code_string,
        )
    else:
        fname = "initial_user_plain_cot.txt" if cfg.provider == "deepseek" else "initial_user_plain.txt"
        initial_user_tpl = load_text(prompts_dir / fname)
        initial_user = initial_user_tpl.format(
            task_obs_code_string=task_obs_code_string,
            task_description=task_description,
        )

    messages = [{"role": "system", "content": initial_system},
                {"role": "user", "content": initial_user}]

    # Provider-specific message packing
    msg_len, msg_assert = 2, 4
    if cfg.provider in {"anthropic", "deepseek", "deepseek-api", "deepinfra"}:
        messages = [{"role": "user", "content": messages[0]["content"] + "\n " + messages[1]["content"]}]
        msg_len, msg_assert = 1, 3

    return messages, msg_len, msg_assert, code_output_tip, execution_error_feedback, policy_feedback, code_feedback



def apply_suffix_to_task_code(task_code: str, task_name: str, suffix: str) -> str:
    """Ensure task class/name gets suffixed consistently before training."""
    return task_code.replace(task_name, task_name + suffix)
