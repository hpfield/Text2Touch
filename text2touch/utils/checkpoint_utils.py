from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from utils.misc import get_checkpoint_filepath, extract_best_pth_path, extract_user_content
from utils.prompt_utils import load_text


def init_from_checkpoint(
    cfg,
    messages: List[Dict[str, str]],
    dummy_failure: float = -10000.0,
):
    """
    If cfg.checkpoint.use is True, extend `messages` with the previous best LLM content
    and user prompt to continue training; otherwise return safe defaults.

    Returns:
        messages, checkpoint_arg, max_success_overall,
        max_reward_code_path, best_response_overall
    """
    logging.info(f"Using Checkpoint: {cfg.checkpoint.use}")
    if not cfg.checkpoint.use:
        return messages, None, dummy_failure, None, None

    # 1) Find model/log paths for visibility
    logging.info(f"Checkpoint Human Feedback: {cfg.checkpoint.human_feedback}")
    checkpoint_model_path = get_checkpoint_filepath(cfg.checkpoint.logdir)
    logging.info(f"Checkpoint Model Path: {checkpoint_model_path}")

    # 2) Load the prior LLM reward (assistant) and the user continuation prompt
    reward_file = Path(cfg.checkpoint.reward_file)
    if not reward_file.exists():
        logging.warning(f"checkpoint.reward_file not found: {reward_file}. "
                        f"Continuing without seeding assistant content.")
        checkpoint_llm = ""
    else:
        checkpoint_llm = load_text(reward_file)

    try:
        checkpoint_user = extract_user_content(cfg.checkpoint.logdir)
    except Exception as e:
        logging.warning(f"Failed to extract user content from logdir '{cfg.checkpoint.logdir}': {e}")
        checkpoint_user = "Continue from previous attempt and improve the reward."

    if checkpoint_llm:
        messages += [{"role": "assistant", "content": checkpoint_llm}]
    messages += [{"role": "user", "content": checkpoint_user}]

    # 3) By default we start new training unless explicitly resuming a PPO state in-loop
    checkpoint_arg = None

    # 4) Seed the running best stats from cfg (useful when resuming a half-done run)
    max_success_overall = cfg.checkpoint.max_success
    max_reward_code_path = f"Starting checkpoint: {cfg.checkpoint.reward_file}" if checkpoint_llm else None
    best_response_overall = checkpoint_llm if checkpoint_llm else None

    return (
        messages,
        checkpoint_arg,
        max_success_overall,
        max_reward_code_path,
        best_response_overall,
    )


def iter_checkpoint_arg(cfg, iter_idx: int, workspace_dir: Path) -> Optional[str]:
    """
    For iterations after 0, return a PPO `checkpoint=<path>` argument pointing to the
    best .pth found in the current workspace. Otherwise, return None.
    """
    if cfg.checkpoint.use and iter_idx != 0:
        try:
            best_path = extract_best_pth_path(workspace_dir)
            if best_path:
                return f"checkpoint={best_path}"
        except Exception as e:
            logging.warning(f"Could not resolve best checkpoint path from '{workspace_dir}': {e}")
    return None
