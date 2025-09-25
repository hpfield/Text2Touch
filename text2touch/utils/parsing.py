import re
import ast
import shutil
import logging
from pathlib import Path

def extract_code_from_response(response: str) -> str:
    for pattern in (r'```python(.*?)```', r'```(.*?)```', r'"""(.*?)"""', r'""(.*?)""', r'"(.*?)"'):
        m = re.search(pattern, response, re.DOTALL)
        if m:
            return m.group(1).strip()
    return response

def get_function_signature(code_string: str):
    module = ast.parse(code_string)
    fns = [n for n in module.body if isinstance(n, ast.FunctionDef)]
    if not fns:
        return None
    fn = fns[0]
    args = [a.arg for a in fn.args.args]
    signature = fn.name + '(self.' + ', self.'.join(args) + ')'
    return signature, args

def parse_save_response(
    response_cur: str,
    response_id: int,
    task_code_string: str,
    output_file: Path,
    iter_idx: int,
):
    try:
        code_string = extract_code_from_response(response_cur)
        # Trim preamble imports if present
        lines = code_string.split("\n")
        for i, line in enumerate(lines):
            if line.strip().startswith("def "):
                code_string = "\n".join(lines[i:])
                break
        gpt_reward_signature, _ = get_function_signature(code_string)
    except Exception:
        logging.info(f"Iteration {iter_idx}: Code Run {response_id} cannot parse function signature!")
        with open(f"env_iter{iter_idx}_response{response_id}_unparsed_response.txt", "w") as f:
            f.write(response_cur + "\n")
        return "", ""

    indent = " " * 8
    reward_signature = "\n".join(
        indent + line for line in [
            f"self.rew_buf[:], self.rew_dict = {gpt_reward_signature}",
            "self.extras['gpt_reward'] = self.rew_buf.mean()",
            "for rew_state in self.rew_dict: self.extras[rew_state] = self.rew_dict[rew_state].mean()",
        ]
    )

    if "def compute_reward(self)" in task_code_string:
        task_code_string_iter = task_code_string.replace(
            "def compute_reward(self):", "def compute_reward(self):\n" + reward_signature
        )
    elif "def compute_reward(self, actions)" in task_code_string:
        task_code_string_iter = task_code_string.replace(
            "def compute_reward(self, actions):", "def compute_reward(self, actions):\n" + reward_signature
        )
    else:
        raise NotImplementedError

    with open(output_file, "w") as f:
        f.write(task_code_string_iter + "\n")
        f.write("from typing import Tuple, Dict\nimport math\nimport torch\nfrom torch import Tensor\n")
        if "@torch.jit.script" not in code_string:
            code_string = "@torch.jit.script\n" + code_string
        f.write(code_string + "\n")

    with open(f"env_iter{iter_idx}_response{response_id}_rewardonly.py", "w") as f:
        f.write(code_string + "\n")
    with open(f"env_iter{iter_idx}_response{response_id}_unparsed_response.txt", "w") as f:
        f.write(response_cur + "\n")
    shutil.copy(output_file, f"env_iter{iter_idx}_response{response_id}.py")
    return code_string, task_code_string_iter
