import json
import time
import argparse
import requests
from transformers import AutoTokenizer

TIMEOUT = 3600
MAX_CONTEXT_LEN = 1024

def get_response(text, sglang_ip, tokenizer):
    url = sglang_ip
    request_data = {
        "text": text,
        "sampling_params": {
            'max_new_tokens': MAX_CONTEXT_LEN,
            'temperature': 0.8,
            "stop": [tokenizer.eos_token],
        },
        "stream": True,
    }

    response = requests.post(
        url + '/generate',
        json=request_data,
        headers={"Content-Type": "application/json"},
        timeout=TIMEOUT,
    )

    if 200 <= response.status_code < 300:
        output = ""
        for chunk in response.iter_lines(decode_unicode=False):
            chunk = chunk.decode("utf-8")
            if chunk and chunk.startswith("data:"):
                if chunk == "data: [DONE]":
                    break
                data = json.loads(chunk[5:].strip("\n"))
                if "text" in data:
                    output = data["meta_info"]
        return output
    else:
        return None


def sglang_eval(sglang_ip, data, model_cate, model_path):
    metrics = {}
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if model_cate.lower() == "qwen2.5":
        system_prompt = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    
    for key in data:    # category
        # if key != "math_reasoning":
        #     continue
        for turns in data[key]: # each turns
            multi_turn = []
            ans = ""
            for turn in turns:
                if multi_turn == "":
                    multi_turn.extend(
                        [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": turn}
                        ]
                    )
                else:
                    multi_turn.extend(
                        [
                            {"role": "assistant", "content": ans},
                            {"role": "user", "content": turn}
                        ]
                    )
                text = tokenizer.apply_chat_template(
                    multi_turn,
                    tokenize=False,
                    add_generation_prompt=True
                )
                response = get_response(text, sglang_ip, tokenizer)
                if key not in metrics:
                    metrics[key] = []
                metrics[key].append(response["spec_accept_length"])
                time.sleep(1)
                response = requests.post(
                    f"{sglang_ip}/flush_cache",
                )
    
    for key in metrics:
        avg = sum(metrics[key]) / len(metrics[key])
        print(key, "average accept length:", avg)


def catch_data(data_path):
    data = {}
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj["category"] not in data:
                data[obj["category"]] = []
            data[obj["category"]].append(obj["turns"])

    return data


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="")
    parser.add_argument("--model_path", type=str, default="")
    parser.add_argument("--sglang-ip", type=str, required=True)
    parser.add_argument("--model-cate", type=str, default="qwen2.5")
    args = parser.parse_args()

    prompts = catch_data(args.data_path)
    sglang_eval(args.sglang_ip, prompts, args.model_cate, args.model_path)