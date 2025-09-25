from omegaconf import DictConfig

def handle_response(cfg: DictConfig, response_cur):
    if cfg.provider == 'openai':
        texts = [c.message.content for c in response_cur.choices]
        return texts, response_cur.usage.prompt_tokens, response_cur.usage.completion_tokens, response_cur.usage.total_tokens
    elif cfg.provider == 'anthropic':
        texts, pt, ct = [], 0, 0
        for r in response_cur:
            texts.append(r.content[0].text)
            pt += r.usage.input_tokens; ct += r.usage.output_tokens
        return texts, pt, ct, pt+ct
    elif cfg.provider == 'groq':
        texts, pt, ct = [], 0, 0
        for r in response_cur:
            texts.append(r.choices[0].message.content)
            pt += r.usage.prompt_tokens; ct += r.usage.completion_tokens
        return texts, pt, ct, pt+ct
    elif cfg.provider == 'deepseek':
        texts = [r['message']['content'] for r in response_cur]
        return texts, 0, 0, 0
    elif cfg.provider == 'google':
        texts, pt, ct, tt = [], 0, 0, 0
        for r in response_cur:
            texts.append(r['candidates'][0]['content']['parts'][0]['text'])
            pt += r["usage_metadata"]["prompt_token_count"]
            ct += r["usage_metadata"]["candidates_token_count"]
            tt += r["usage_metadata"]["total_token_count"]
        return texts, pt, ct, tt
    elif cfg.provider in ('deepseek-api', 'meta', 'mistral'):
        texts, pt, ct = [], 0, 0
        for r in response_cur:
            texts.append(r.choices[0].message.content)
            pt += r.usage.prompt_tokens; ct += r.usage.completion_tokens
        return texts, pt, ct, pt+ct
    elif cfg.provider == 'deepinfra':
        texts, pt, ct = [], 0, 0
        for r in response_cur:
            texts.append(r["content"]); pt += r["prompt_tokens"]; ct += r["completion_tokens"]
        return texts, pt, ct, pt+ct
    else:
        raise ValueError(f"Unknown provider: {cfg.provider}")
