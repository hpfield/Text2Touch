#! This script is required for using gemini in the text2touch pipeline, do not delete
import sys
import json
import copy

try:
    import google.generativeai as genai
except ImportError:
    raise RuntimeError(
        "google.generativeai is not installed in this environment. "
        "Make sure conda env 'gemini' has google-generativeai installed."
    )

def main():
    raw_input = sys.stdin.read()
    data = copy.deepcopy(json.loads(raw_input))

    api_key = data["api_key"]
    model_name = data["model"]
    temperature = data["temperature"]
    messages = data["messages"] 

    system_prompt = messages[0]["content"]
    messages = messages[1:]
    # Alter formatting for gemini
    for message in messages:
        if message["role"] == "assistant":
            message["role"] = "model"
        if message.get("content"):
            message["parts"] = message.pop("content")

    genai.configure(api_key=api_key)

    model = genai.GenerativeModel(model_name, system_instruction=system_prompt)

    response = model.generate_content(
        messages,
        generation_config = genai.GenerationConfig(
        max_output_tokens=16384,
        temperature=temperature,
    )
    )

    response = response.to_dict()
    output = {"response": response}
    print(json.dumps(output))

if __name__ == "__main__":
    main()
