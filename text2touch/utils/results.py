import numpy as np
from utils.monitor import filter_traceback
from utils.file_utils import load_tensorboard_logs

def gather_results(cfg, 
                   response_id, 
                   execution_error_feedback, 
                   code_output_tip, 
                   DUMMY_FAILURE, 
                   timeout,
                   policy_feedback,
                   code_feedback):
    rl_filepath = f"env_iter{iter}_response{response_id}.txt"
    code_path = f"env_iter{iter}_response{response_id}.py"
    try:
        with open(rl_filepath, 'r') as f:
            stdout_str = f.read() 
    except: 
        content = execution_error_feedback.format(traceback_msg="Code Run cannot be executed due to function signature error! Please re-write an entirely new reward function!")
        content += code_output_tip
        return code_path, content, DUMMY_FAILURE, DUMMY_FAILURE

    content = ''
    traceback_msg = filter_traceback(stdout_str)

    if traceback_msg == '' and timeout[response_id] == False:
        # If RL execution has no error, provide policy statistics feedback
        exec_success = True
        lines = stdout_str.split('\n')
        for i, line in enumerate(lines):
            if line.startswith('Tensorboard Directory:'):
                break 
        tensorboard_logdir = line.split(':')[-1].strip() 
        tensorboard_logs = load_tensorboard_logs(tensorboard_logdir)
        max_iter = np.array(tensorboard_logs['gt_reward']).shape[0]
        epoch_freq = max(int(max_iter // 10), 1)
        
        content += policy_feedback.format(epoch_freq=epoch_freq)
        
        # Compute Correlation between Human-Engineered and GPT Rewards
        if "gt_reward" in tensorboard_logs and "gpt_reward" in tensorboard_logs:
            gt_reward = np.array(tensorboard_logs["gt_reward"])
            gpt_reward = np.array(tensorboard_logs["gpt_reward"])
            reward_correlation = np.corrcoef(gt_reward, gpt_reward)[0, 1]

        # Add reward components log to the feedback
        for metric in tensorboard_logs:
            if "/" not in metric:
                metric_cur = ['{:.2f}'.format(x) for x in tensorboard_logs[metric][::epoch_freq]]
                metric_cur_max = max(tensorboard_logs[metric])
                metric_cur_mean = sum(tensorboard_logs[metric]) / len(tensorboard_logs[metric])
                if "consecutive_successes" == metric:
                    success_metric = metric_cur_mean if cfg.metric == 'mean' else metric_cur_max
                metric_cur_min = min(tensorboard_logs[metric])
                if metric != "gt_reward" and metric != "gpt_reward":
                    if metric != "consecutive_successes":
                        metric_name = metric 
                    else:
                        metric_name = "task_score"
                    content += f"{metric_name}: {metric_cur}, Max: {metric_cur_max:.2f}, Mean: {metric_cur_mean:.2f}, Min: {metric_cur_min:.2f} \n"                    
                else:
                    # Provide ground-truth score when success rate not applicable
                    if "consecutive_successes" not in tensorboard_logs:
                        content += f"ground-truth score: {metric_cur}, Max: {metric_cur_max:.2f}, Mean: {metric_cur_mean:.2f}, Min: {metric_cur_min:.2f} \n"                    
        content += code_feedback  
    else:
        # Otherwise, provide execution traceback error feedback
        content += execution_error_feedback.format(traceback_msg=traceback_msg)
        return code_path, content, DUMMY_FAILURE, DUMMY_FAILURE

    return code_path, content, success_metric, reward_correlation
