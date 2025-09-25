import os
import re
from utils.extract_task_code import file_to_string

def get_best_reward(logdir: str) -> str:
    with open(os.path.join(logdir, 'text2touch.log'), 'r') as f:
        lines = f.readlines()
    best_path = None
    for line in lines:
        if 'Best Reward Code Path: ' in line:
            best_path = line.split('Best Reward Code Path: ', 1)[1].strip()
            break
    if not best_path:
        return ''
    reward_file = best_path.replace('.py', '_rewardonly.py')
    return file_to_string(os.path.join(logdir, reward_file))

def extract_user_content(directory_path: str) -> str | None:
    log = file_to_string(os.path.join(directory_path, 'text2touch.log'))
    marker = 'User Content:'
    i = log.rfind(marker)
    if i == -1:
        return None
    body = log[i+len(marker):]
    end = 'Personal feedback after watching the trained model perform the task:'
    j = body.find(end)
    if j == -1:
        alt = "(4) Most importantly, the reward code's input variables must contain only attributes of the provided environment class definition (namely, variables that have prefix self.). Under no circumstance can you introduce new input variables."
        j = body.find(alt)
        if j == -1:
            return None
        end = alt
    return body[: j + len(end)].strip()

def get_checkpoint_filepath(directory_path: str) -> str | None:
    log = file_to_string(os.path.join(directory_path, 'text2touch.log'))
    i = log.rfind('No path found after')
    if i == -1:
        return None
    line = log[i: log.find('\n', i)] if '\n' in log[i:] else log[i:]
    prefix = 'No path found after '
    if prefix not in line:
        return None
    path = line.split(prefix, 1)[1].strip()
    return path.split('stage1_tb')[0] + 'stage1_nn/best.pth' if 'stage1_tb' in path else None

def extract_best_pth_path(directory_path: str) -> str | None:
    log = file_to_string(os.path.join(directory_path, 'text2touch.log'))
    matches = re.findall(r'Iteration (\d+): Best Generation ID: (\d+)', log)
    if not matches:
        return None
    it, gid = matches[-1]
    resp_file = os.path.join(directory_path, f'env_iter{it}_response{gid}.txt')
    if not os.path.exists(resp_file):
        return None
    content = file_to_string(resp_file)
    m = re.search(r'^Network Directory: (.*)', content, re.MULTILINE)
    if not m:
        return None
    return os.path.join(m.group(1).strip(), 'best.pth')
