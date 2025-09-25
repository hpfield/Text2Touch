import json
import time
import asyncio
import logging
from omegaconf import DictConfig
from utils.codegen.normalize import handle_response

def generate_code(cfg, messages, iter):
    """
    Runs code generation with retry/backoff and aggregates responses/tokens.
    Relies on outer-scope variables: cfg, messages, iter (iteration counter).
    Returns: responses, prompt_tokens, total_completion_token, total_token
    """
    responses = []
    response_cur = None
    total_samples = 0
    total_token = 0
    total_completion_token = 0
    prompt_tokens = 0  # will be set by handle_response

    llm_client = get_llm_client(cfg)
    logging.info("got client")

    sample = cfg.sample
    chunk_size = sample if "gpt-3.5" in getattr(cfg, "model", "") else 4

    logging.info(f"Iteration {iter}: Generating {sample} samples with {cfg.model}")

    while total_samples < sample:
        response_cur = None
        for attempt in range(1000):
            try:
                if cfg.provider == 'deepinfra':
                    response_cur = asyncio.run(llm_client(messages, chunk_size))
                else:
                    response_cur = llm_client(messages, chunk_size)
                total_samples += chunk_size
                break
            except Exception as e:
                if attempt >= 10:
                    chunk_size = max(int(chunk_size / 2), 1)
                    print("Current Chunk Size", chunk_size)
                logging.info(f"Attempt {attempt+1} failed with error: {e}")
                time.sleep(1)

        if response_cur is None:
            logging.info("Code terminated due to too many failed attempts!")
            raise RuntimeError("Too many failed attempts to get a response.")

        responses_cur, prompt_tok, completion_tok, total_tok_cur = handle_response(cfg, response_cur)
        responses.extend(responses_cur)
        prompt_tokens = prompt_tok  # keep latest prompt token count (matches original behavior)
        total_completion_token += completion_tok
        total_token += total_tok_cur

    return responses, prompt_tokens, total_completion_token, total_token

def get_llm_client(cfg: DictConfig):
    if cfg.provider == 'openai':
        from openai import OpenAI
        client = OpenAI(api_key=cfg.api_key)
        return lambda messages, sample: client.chat.completions.create(
            model=cfg.model, messages=messages, temperature=cfg.temperature, n=sample, reasoning_effort="high",
        )
    elif cfg.provider == 'anthropic':
        from anthropic import Anthropic
        client = Anthropic(api_key=cfg.api_key)
        def anthropic_client(messages, sample):
            return [
                client.messages.create(model=cfg.model, temperature=cfg.temperature, max_tokens=1024, messages=messages)
                for _ in range(sample)
            ]
        return anthropic_client
    elif cfg.provider == 'groq':
        from groq import Groq
        client = Groq(api_key=cfg.api_key)
        def groq_client(messages, sample):
            out = []
            for _ in range(sample):
                out.append(client.chat.completions.create(
                    model=cfg.model, messages=messages, temperature=cfg.temperature, max_tokens=1024
                ))
                time.sleep(2)
            return out
        return groq_client
    elif cfg.provider == 'deepseek':
        from ollama import chat
        def deepseek_client(messages, sample):
            return [
                chat(model=cfg.model, messages=messages, options={'temperature': cfg.temperature, 'num_ctx': 16384, 'mirostat_tau': 4.0, 'num_predict': -1}, keep_alive=0.1)
                for _ in range(sample)
            ]
        return deepseek_client
    elif cfg.provider == 'google':
        def gemini_client(messages, sample):
            out = []
            for _ in range(sample):
                data = dict(api_key=cfg.api_key, model=cfg.model, temperature=cfg.temperature, messages=messages)
                output_str = subprocess.check_output([cfg.gemini_python_path, cfg.gemini_subprocess_path], input=json.dumps(data), text=True)
                out.append(json.loads(output_str)["response"])
            return out
        return gemini_client
    elif cfg.provider == 'deepseek-api':
        from openai import OpenAI
        client = OpenAI(api_key=cfg.api_key, base_url="https://api.deepseek.com")
        def deepseek_client(messages, sample):
            return [
                client.chat.completions.create(model=cfg.model, messages=messages, temperature=cfg.temperature, stream=False, max_tokens=8192)
                for _ in range(sample)
            ]
        return deepseek_client
    elif cfg.provider == 'meta':
        from openai import OpenAI
        client = OpenAI(api_key=cfg.api_key, base_url="https://api.llama-api.com")
        def meta_client(messages, sample):
            return [client.chat.completions.create(model=cfg.model, messages=messages, temperature=cfg.temperature) for _ in range(sample)]
        return meta_client
    elif cfg.provider == 'mistral':
        from mistralai import Mistral
        client = Mistral(api_key=cfg.api_key)
        def mistral_client(messages, sample):
            return [client.chat.complete(model=cfg.model, messages=messages, temperature=cfg.temperature) for _ in range(sample)]
        return mistral_client
    elif cfg.provider == 'deepinfra':
        from openai import OpenAI
        client = OpenAI(api_key=cfg.api_key, base_url="https://api.deepinfra.com/v1/openai")
        def stream_api_call_sync(messages, client=client):
            accumulated, prompt_tokens, completion_tokens, start = "", 0, 0, time.time()
            chat_completion = client.chat.completions.create(
                model=cfg.model, messages=messages, temperature=cfg.temperature, stream=True, max_tokens=8192, timeout=1800
            )
            try:
                for event in chat_completion:
                    if time.time() - start > 1800: break
                    if event.choices[0].finish_reason:
                        prompt_tokens = event.usage["prompt_tokens"]
                        completion_tokens = event.usage["completion_tokens"]
                    else:
                        accumulated += event.choices[0].delta.content
            except Exception as e:
                accumulated += "\nStream error encountered: " + str(e)
            return {
                "content": accumulated,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
        async def deepinfra_client(messages, sample):
            loop = asyncio.get_running_loop()
            tasks = [loop.run_in_executor(None, stream_api_call_sync, messages) for _ in range(sample)]
            return await asyncio.gather(*tasks)
        return deepinfra_client
    else:
        raise ValueError(f"Unknown provider: {cfg.provider}")
