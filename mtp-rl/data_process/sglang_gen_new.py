import multiprocessing
import json
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import deque
import os
import random
import requests
import time
from traceback import print_exc
from multiprocessing import Pool
from transformers import AutoTokenizer

proc_num, thread_num = 32, 32 #数字大小根据server副本数调整
save_dir = ''
input_dir = ''
# dataset_list = ["sharegpt_train.jsonl", "OpenThoughts-114k-math.jsonl", "ultrachat_200k.jsonl"]
dataset_list = ["KodCode-V1-SFT-R1.jsonl"]

TIMEOUT = 3600
MAX_CONTEXT_LEN = 4096
ip = "http://127.0.0.1:30000"

tokenizer = AutoTokenizer.from_pretrained("")# Qwen2.5-7B-Instruct/")
system_prompt = ""
if "qwen2.5" in save_dir.lower():
    system_prompt = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

def get_resp(prompt, tokenizer):
    for _ in range(10):
        try:
            url = ip
            request_data = {
                "text": prompt,
                "sampling_params": {
                    'max_new_tokens': max(MAX_CONTEXT_LEN - len(tokenizer(prompt).input_ids), 1),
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
                            output = data["text"]
                        # print(output[prev:], end="", flush=True)
                        # prev = len(output)
                return output
            else:
                return None
        except:
            time.sleep(1)
            print_exc()
            continue
    return None

def record_processed(data, proc_rank):
    target_path = f"{save_dir}/{proc_rank}.jsonl"
    with open(target_path, 'a+') as f:
        s = json.dumps(data, ensure_ascii=False)
        f.write(s + '\n')
    os.makedirs(os.path.dirname(f"{save_dir}/completion_ids/_id_{proc_rank}.txt"), exist_ok=True)
    with open(f"{save_dir}/completion_ids/_id_{proc_rank}.txt", 'a+') as f:
        f.write(str(data['id']) + '\n')

def thread_process_data(dq_tuple):
    proc_rank, data_queue = dq_tuple
    while data_queue:
        data = data_queue.popleft()
        temp_data = data.copy()
        if temp_data["messages"][0]["from"].lower() != "assistant":
            prompt = temp_data["messages"][0]["value"]

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        response = get_resp(text, tokenizer)
        if response is None:
            data_queue.append(data)
            continue
        else:
            res_len = len(tokenizer(response).input_ids)
    
            data.update({'response': response, 'response_len': res_len})       
            record_processed(data, proc_rank)

def proc_process_file(dics):
    proc_rank, dics = dics
    dq = deque(dics)
    dq_tuple = (proc_rank, dq)
    with ThreadPoolExecutor(max_workers=thread_num) as executor:
        futures = [executor.submit(thread_process_data, dq_tuple) for _ in range(thread_num)]

os.makedirs(save_dir + f"/completion_ids", exist_ok=True)
exist_ids_set = set()
dirs = os.listdir(save_dir + f"/completion_ids")
for d in tqdm(dirs):
    if d.endswith('.txt') and d.startswith('_id_'):
        lines = open(f'{save_dir}/completion_ids/{d}').readlines()
        for line in lines:
            exist_ids_set.add(line.strip())

for filename in os.listdir(f'{save_dir}/completion_ids'):
    file_path = os.path.join(f'{save_dir}/completion_ids', filename)
    if os.path.isfile(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                exist_ids_set.add(line.strip())

dics = []
for dataset in dataset_list:
    lines = open(os.path.join(input_dir, dataset), 'r').readlines()
    for line in tqdm(lines):
        dic = json.loads(line.strip())
        if str(dic['id']) in exist_ids_set:
            continue
        dics.append(dic)
print("Generation numbers: ", len(dics))

dics_list = []
for i in range(proc_num):
    this_list = dics[i * len(dics) // proc_num:(i + 1) * len(dics) // proc_num]
    dics_list.append(
        (i, this_list)
    )

del dics

with multiprocessing.Pool(processes=proc_num) as pool:
    pool.map(proc_process_file, dics_list)
