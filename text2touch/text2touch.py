from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
import re, shlex

import hydra
import matplotlib.pyplot as plt
import numpy as np

from utils.create_task import create_task
from utils.prompt_utils import (
    resolve_env_files,
    load_text,
    select_reward_signature,
    compose_initial_prompts,
)
from utils.checkpoint_utils import init_from_checkpoint, iter_checkpoint_arg
from utils.gpu import set_freest_gpu, wait_for_model_termination
from utils.monitor import block_until_training
from utils.parsing import parse_save_response
from utils.codegen.clients import generate_code
from utils.results import gather_results


# Project paths
TEXT2TOUCH_ROOT_DIR = Path.cwd()
ISAAC_ROOT_DIR = TEXT2TOUCH_ROOT_DIR / ".." / "isaacgymenvs" / "isaacgymenvs"
ALLEGRO_ROOT_DIR = TEXT2TOUCH_ROOT_DIR / ".." / "allegro_gym" / "smg_gym"
PROMPTS_DIR = TEXT2TOUCH_ROOT_DIR / "utils" / "prompts"
SCRIPTS_DIR = TEXT2TOUCH_ROOT_DIR / "utils" / "training"


@hydra.main(config_path="cfg", config_name="config", version_base="1.1")
def main(cfg) -> None:
    workspace_dir = Path.cwd()
    logging.info(f"Workspace: {workspace_dir}")
    logging.info(f"Project Root: {TEXT2TOUCH_ROOT_DIR}")

    # Core config
    task = cfg.env.task
    task_description = cfg.env.description
    suffix = cfg.suffix
    model = cfg.model
    sample = cfg.sample

    logging.info(f"LLM Provider: {cfg.provider}")
    logging.info(f"Using LLM: {model}")
    logging.info(f"Task: {task}")
    logging.info(f"env: {cfg.env.env_name}")
    logging.info(f"Task description: {task_description}")
    logging.info(f"Gravity Curriculum: {cfg.gravity}")
    logging.info(f"Bonus Penalty: {cfg.bonus_penalty}")
    logging.info(f"Modified Reward Signature: {cfg.modified_reward_signature}")

    env_name = cfg.env.env_name.lower().strip()
    task_file, task_obs_file = resolve_env_files(
        env_name, TEXT2TOUCH_ROOT_DIR, bonus_penalty=cfg.bonus_penalty
    )

    # Load environment source text
    task_code_string = load_text(task_file)
    task_obs_code_string = load_text(task_obs_file)

    # Destination file used by PPO training
    output_file = ALLEGRO_ROOT_DIR / "tasks" / "gaiting" / f"{env_name}{suffix.lower()}.py"

    # Reward signature + initial prompts
    reward_signature_text = select_reward_signature(cfg, PROMPTS_DIR)
    shutil.copy(task_obs_file, "env_init_obs.py")

    (
        messages,
        msg_len,
        msg_assert,
        code_output_tip,
        execution_error_feedback,
        policy_feedback,
        code_feedback,
    ) = compose_initial_prompts(
        cfg=cfg,
        task_obs_code_string=task_obs_code_string,
        task_description=task_description,
        prompts_dir=PROMPTS_DIR,
        project_root=TEXT2TOUCH_ROOT_DIR,
        reward_signature_text=reward_signature_text,
    )

    with open("messages_iter_0.json", "w") as f:
        json.dump(messages, f, indent=4)

    DUMMY_FAILURE = -10000.0

    # Restore from checkpoint if present
    (
        messages,
        checkpoint_arg,
        max_success_overall,
        max_reward_code_path,
        best_response_overall,
    ) = init_from_checkpoint(cfg, messages, dummy_failure=DUMMY_FAILURE)

    max_iterations = cfg.max_iterations

    # Ensure task name is suffixed in code
    task_code_string = task_code_string.replace(task, task + suffix)

    # Create Task YAMLs
    create_task(f"{ALLEGRO_ROOT_DIR}/ppo_adapt_helpers", cfg.env.task, cfg.env.env_name, suffix)

    # Tracking
    max_successes = []
    max_successes_reward_correlation = []
    execute_rates = []
    best_code_paths = []
    max_success_reward_correlation_overall = DUMMY_FAILURE

    # === Reward function generation loop ===
    for iter_idx in range(cfg.iteration):

        responses, prompt_tokens, total_completion_token, total_token = generate_code(cfg, messages, iter_idx)

        if sample == 1:
            logging.info(f"Iteration {iter_idx}: Model Output:\n {responses[0]}\n")

        logging.info(
            f"Iteration {iter_idx}: Prompt Tokens: {prompt_tokens}, "
            f"Completion Tokens: {total_completion_token}, Total Tokens: {total_token}"
        )

        if cfg.provider == "deepseek":
            logging.info("Waiting for deepseek-r1 to free up memory...")
            wait_for_model_termination("deepseek-r1:32b")

        # Prepare per-sample runs
        code_runs, rl_runs, timeout = [], [], []
        task_code_string_iters = [None] * sample

        for response_id in range(sample):
            response_cur = responses[response_id]
            logging.info(f"Iteration {iter_idx}: Processing Code Run {response_id}")

            # Save generated code and concrete env file
            code_string, task_code_string_iter = parse_save_response(
                response_cur, response_id, task_code_string, output_file, iter_idx
            )
            code_runs.append(code_string)
            task_code_string_iters[response_id] = task_code_string_iter

            # Choose GPU and launch training
            set_freest_gpu()
            rl_filepath = f"env_iter{iter_idx}_response{response_id}.txt"
            checkpoint_arg = iter_checkpoint_arg(cfg, iter_idx, workspace_dir)

            values = {
                "ALLEGRO_ROOT_DIR": ALLEGRO_ROOT_DIR,
                "TASK": cfg.env.task,
                "SUFFIX": suffix,
                "MAX_ITERATIONS": max_iterations,
                "GRAVITY": cfg.gravity,
                "NUM_ENVS": cfg.num_envs,
                "MINIBATCH_SIZE": cfg.minibatch_size,
                "CHECKPOINT_ARG": checkpoint_arg if checkpoint_arg else "",
            }
            with open(f"{SCRIPTS_DIR}/allegro_gaiting.txt") as f:
                raw = f.read().format(**values)
            cmd_str = re.sub(r"\\\s*\r?\n", " ", raw).strip()
            command = shlex.split(cmd_str)

            with open(rl_filepath, "w") as f:
                process = subprocess.Popen(command, stdout=f, stderr=f)

            timeout.append(
                block_until_training(
                    rl_filepath, log_status=True, iter_num=iter_idx, response_id=response_id
                )
            )
            rl_runs.append(process)

        # Collect results and construct reflection
        contents, successes, reward_correlations, code_paths = [], [], [], []
        code_feedbacks = []
        exec_success = False

        for response_id, (code_run, rl_run) in enumerate(zip(code_runs, rl_runs)):
            rl_run.communicate()

            (
                code_path,
                content,
                success_metric,
                reward_correlation,
            ) = gather_results(
                cfg,
                response_id,
                execution_error_feedback,
                code_output_tip,
                DUMMY_FAILURE,
                timeout,
                policy_feedback,
                code_feedback,
            )
            code_feedbacks.append(code_feedback)
            code_paths.append(code_path)
            contents.append(content + code_output_tip)
            successes.append(success_metric)
            reward_correlations.append(reward_correlation)

            if success_metric >= 0.0:
                exec_success = True

        # If all failed (for sample>1), repeat this iteration from checkpoint
        if not exec_success and sample != 1:
            execute_rates.append(0.0)
            max_successes.append(DUMMY_FAILURE)
            max_successes_reward_correlation.append(DUMMY_FAILURE)
            best_code_paths.append(None)
            logging.info(
                "All code generation failed! Repeat this iteration from the current message checkpoint!"
            )
            continue

        # Select best by success
        best_sample_idx = int(np.argmax(np.array(successes)))
        best_content = contents[best_sample_idx]
        max_success = successes[best_sample_idx]
        max_success_reward_correlation = reward_correlations[best_sample_idx]
        execute_rate = float(np.sum(np.array(successes) >= 0.0) / sample)

        # Track global best
        iter_improved = False
        if max_success > max_success_overall:
            max_success_overall = max_success
            max_success_reward_correlation_overall = max_success_reward_correlation
            max_reward_code_path = code_paths[best_sample_idx]
            iter_improved = True

        # Persist iteration stats
        execute_rates.append(execute_rate)
        max_successes.append(max_success)
        max_successes_reward_correlation.append(max_success_reward_correlation)
        best_code_paths.append(code_paths[best_sample_idx])

        metric_name = "Best Mean Success:" if cfg.metric == "mean" else "Max Success:"
        logging.info(
            f"Iteration {iter_idx}: {metric_name} {max_success}, "
            f"Execute Rate: {execute_rate}, "
            f"Max Success Reward Correlation: {max_success_reward_correlation}"
        )
        logging.info(f"Iteration {iter_idx}: Best Generation ID: {best_sample_idx}")
        logging.info(
            f"Iteration {iter_idx}: {'Improved on previous best' if iter_improved else 'No improvement on previous best'}"
        )
        logging.info(f"Iteration {iter_idx}: Model Output Content:\n{responses[best_sample_idx]}\n")
        logging.info(f"Iteration {iter_idx}: User Content:\n{best_content}\n")

        # Plot summary
        fig, axs = plt.subplots(2, figsize=(6, 6))
        fig.suptitle(f"{cfg.env.task}")

        x_axis = np.arange(len(max_successes))
        axs[0].plot(x_axis, np.array(max_successes))
        axs[0].set_title("Max Success")
        axs[0].set_xlabel("Iteration")

        axs[1].plot(x_axis, np.array(execute_rates))
        axs[1].set_title("Execute Rate")
        axs[1].set_xlabel("Iteration")

        fig.tight_layout(pad=3.0)
        plt.savefig("summary.png")
        np.savez(
            "summary.npz",
            max_successes=max_successes,
            execute_rates=execute_rates,
            best_code_paths=best_code_paths,
            max_successes_reward_correlation=max_successes_reward_correlation,
        )

        # Update conversation
        if len(messages) == msg_len:
            messages += [{"role": "assistant", "content": responses[best_sample_idx]}]
            messages += [{"role": "user", "content": best_content}]
        else:
            assert len(messages) == msg_assert
            messages[-2] = {"role": "assistant", "content": responses[best_sample_idx]}
            messages[-1] = {"role": "user", "content": best_content}

        with open(f"messages_iter_{iter_idx}.json", "w") as f:
            json.dump(messages, f, indent=4)

    # Final report
    if max_reward_code_path is None:
        logging.info("All iterations of code generation failed, aborting...")
        logging.info(
            "Please double check the output env_iter*_response*.txt files for repeating errors!"
        )
        exit()

    logging.info(
        f"Task: {task}, Max Training Success {max_success_overall}, "
        f"Correlation {max_success_reward_correlation_overall}, "
        f"Best Reward Code Path: {max_reward_code_path}"
    )


if __name__ == "__main__":
    main()
