import os
import json
import subprocess
import time
import ollama

def get_freest_gpu() -> int:
    sp = subprocess.Popen(['gpustat', '--json'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out_str, _ = sp.communicate()
    gpustats = json.loads(out_str.decode('utf-8'))
    return min(gpustats['gpus'], key=lambda x: x['memory.used'])['index']

def set_freest_gpu() -> None:
    os.environ['CUDA_VISIBLE_DEVICES'] = str(get_freest_gpu())

def wait_for_model_termination(model_name: str, check_interval: int = 3) -> None:
    start = time.time()
    while True:
        active = ollama.ps()
        if all(model_name not in str(p) for p in active):
            break
        time.sleep(check_interval)
