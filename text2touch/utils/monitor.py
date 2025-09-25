import time
import logging
from utils.extract_task_code import file_to_string

def filter_traceback(s: str) -> str:
    lines = s.split('\n')
    filtered = []
    for i, line in enumerate(lines):
        if line.startswith('Traceback'):
            for j in range(i, len(lines)):
                if "HYDRA_FULL_ERROR=1" in lines[j]:
                    break
                filtered.append(lines[j])
            return '\n'.join(filtered)
        elif "out of memory" in line:
            return "Failed to allocate memory. Ignore this one."
    return ''

def block_until_training(rl_filepath: str, log_status=False, iter_num=-1, response_id=-1) -> bool:
    start = time.time()
    timeout = 60
    while time.time() - start < timeout:
        rl_log = file_to_string(rl_filepath)
        has_progress = ("Agent Steps:" in rl_log) or ("fps step" in rl_log)
        has_error = ("Traceback" in rl_log) or ("out of memory" in rl_log)
        if has_progress or has_error:
            if log_status and has_progress:
                logging.info(f"Iteration {iter_num}: Code Run {response_id} successfully training!")
                return False
            if log_status and "Traceback" in rl_log:
                logging.info(f"Iteration {iter_num}: Code Run {response_id} execution error!")
            if log_status and "out of memory" in rl_log:
                logging.info(f"Iteration {iter_num}: Code Run {response_id} memory error!")
            return True
        time.sleep(0.5)
    logging.info(f"Iteration {iter_num}: Code Run {response_id} timed out after 60 seconds.")
    return True

def block_until_exit(view_filepath: str, iter_num=-1, response_id=-1, view_process=None) -> None:
    start = time.time()
    timeout = 30
    while time.time() - start < timeout:
        if 'Finished' in file_to_string(view_filepath):
            logging.info(f'Trained model Iteration {iter_num}: Code Run {response_id} Successfully viewed.')
            break
        time.sleep(0.5)
    logging.info('timed out')
    if view_process:
        view_process.terminate()
        view_process.wait()
