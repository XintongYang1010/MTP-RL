import pandas as pd
import glob
from tqdm import tqdm
import os
import json
from transformers import AutoTokenizer
import textwrap

tokenizer = AutoTokenizer.from_pretrained("")

def acquire_parquet_data(dataset_name):
    if "sharegpt" in dataset_name:
        combined_df = pd.read_json(f"{dataset_name}", lines=True)
    else:
        if "ultrachat_200k" in dataset_name:
            file_pattern =  f"{dataset_name}/data/train_sft*.parquet"
        elif "KodCode-V1-SFT-R1" in dataset_name:
            file_pattern = f"{dataset_name}/data/train-*.parquet"
        else:
            file_pattern = f"{dataset_name}/data/*.parquet"
        file_paths = sorted(glob.glob(file_pattern))

        dfs = []
        for file_path in tqdm(file_paths, desc="Reading", unit="file"):
            df = pd.read_parquet(file_path)
            dfs.append(df)

        combined_df = pd.concat(dfs, ignore_index=True)
    print(f"The total data of {dataset_name}: {len(combined_df)} lines, {len(combined_df.columns)} columns")

    if "KodCode-V1-SFT-R1" in dataset_name:
        df_leetcode = combined_df[combined_df["subset"] == "Leetcode"]
        df_prefill_all = combined_df[combined_df["subset"] == "Prefill"]
        df_prefill = df_prefill_all.sample(frac=0.5, random_state=42)
        df_taco_all = combined_df[combined_df["subset"] == "Taco"]
        df_taco = df_taco_all.sample(frac=0.25, random_state=42)
        combined_df = pd.concat([df_leetcode, df_prefill, df_taco], ignore_index=True)
        print("The final number of data:", len(combined_df))
    
    return combined_df


def gen_datasets(dataset_list):
    output_path, num = "data_process/data/", 0
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    for idx, dataset in enumerate(dataset_list):
        combined_df = acquire_parquet_data(dataset[0])
        if ".jsonl" in dataset[0]:
            output_file = os.path.join(output_path, dataset[0])
        else:
            output_file = os.path.join(output_path, dataset[0] + "-renew.jsonl")
        with open(output_file, 'a', encoding='utf-8') as f:
            row_dict, gen_number, gen_start = {}, 0, int(len(combined_df) * dataset[2])
            for idx, row in tqdm(combined_df.iterrows(), total=len(combined_df), desc="merging"):
                if idx < gen_start:
                    continue
                row_data = row.to_dict()
                if "conversations" in row_data:
                    from_role = row_data["conversations"][0]
                elif "messages" in row_data:
                    from_role = row_data["messages"][0]
                
                if "from" in from_role and (from_role["from"] == "gpt" or from_role["from"] == "assistant"):
                    continue
                elif "value" in from_role and from_role["value"].count("?") >= 2 or "content" in from_role and from_role["content"].count("?")>=2:
                    continue

                if "from" in from_role:
                    row_dict["messages"] = [{"from": from_role["from"], "value": from_role["value"]}]
                elif "role" in from_role:
                    row_dict["messages"] = [{"from": from_role["role"], "value": from_role["content"]}]
                
                if "id" in row_data:
                    row_dict["id"] = row_data["id"]
                elif "prompt_id" in row_data:
                    row_dict["id"] = row_data["prompt_id"]
                elif "question_id" in row_data:
                    row_dict["id"] = row_data["question_id"]
                else:
                    row_dict["id"] = str(gen_start + gen_number)
                f.write(json.dumps(row_dict, ensure_ascii=False) + '\n')
                gen_number += 1
                if gen_start + gen_number >= int(len(combined_df) * dataset[1]):
                    break
                    

def check_dataset(output_file):
    exist_ids_set = set()
    dics = {}
    with open(output_file, 'r', encoding='utf-8') as f:
        first_line = f.readline()
        print("The first data: ", first_line)
        
        rest_lines = 0
        for line in f:
            exist_ids_set.add(json.loads(line)["id"])
            if json.loads(line)["id"] not in dics:
                dics[json.loads(line)["id"]] = json.loads(line)
            else:
                print(json.loads(line), dics[json.loads(line)["id"]])
            rest_lines += 1
        total_lines = rest_lines + 1
        print(len(exist_ids_set) + 1)
        print("The total number of lines:", total_lines)


def data_merge():
    res_path = ""
    out_path = ""
    exist_ids_set = {}

    output_files = glob.glob(os.path.join(res_path + "/output", "*.jsonl"))
    current_files = glob.glob(os.path.join(res_path, "*.jsonl"))
    all_files = output_files + current_files
    with open(out_path, "a") as fout:
        for filename in tqdm(all_files, desc="Processing files"):
            with open(filename, "r") as f:
                for line in f:
                    if json.loads(line.strip())["id"] not in exist_ids_set:
                        exist_ids_set[json.loads(line.strip())["id"]] = 1
                        data = json.loads(line.strip())
                        if json.loads(line.strip())["response_len"] >= 16:
                            fout.write(json.dumps(data, ensure_ascii=False) + "\n")
    
    check_dataset(out_path)
                

def calc_dataset():
    res_path = ""
    output_files = glob.glob(os.path.join(res_path + "/output", "*.jsonl"))
    # current_files = glob.glob(os.path.join(res_path + "/completion_ids", "*.text"))
    current_files = glob.glob(os.path.join(res_path, "*.jsonl"))
    all_files = output_files + current_files
    print(f"找到 {len(output_files)}, {len(current_files)} 个 jsonl 文件")
    num = 0
    for file_path in all_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    num += 1
                    # if data["response_len"] >= 32:
                    #     num += 1
                except json.JSONDecodeError:
                    print(f"[WARN] {file_path} 有无法解析的行")
    print(num)


def final_dataset_gen():
    res_path = ""
    dataset_list = [""]
    final_path = ""
    dics = {}
    with open(final_path, "a") as fout:
        for dataset in dataset_list:
            with open(os.path.join(res_path, dataset), "r") as f:
                for line in f:
                    temp_data = json.loads(line.strip())
                    data = temp_data.copy()
                    data["messages"] = [{"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.", "loss": False},
                                        {"role": "user", "content": temp_data["messages"][0]["value"], "loss": False},
                                        {"role": "assistant", "content": temp_data["response"], "loss": True}
                                    ]
                    data["id"] = str(data["id"])
                    if json.loads(line)["id"] not in dics:
                        dics[json.loads(line)["id"]] = json.loads(line)
                        fout.write(json.dumps(data, ensure_ascii=False) + "\n")
    
    check_dataset(final_path)
    

def eval_math_data_convert():
    input_path = ""
    out_path = ""
    with open(out_path, "a") as fout:
        with open(input_path, "r") as f:
            for line in f:
                temp_data = json.loads(line.strip())
                data = {}
                # data["label"] = temp_data["answer"]
                # data["prompt"] = [
                #     {
                #         "role": "user",
                #         "content": temp_data["problem"]
                #     }
                # ]
                data["label"] = temp_data["label"]
                data["prompt"] = temp_data["prompt"][0]["content"]
                fout.write(json.dumps(data, ensure_ascii=False) + "\n")


def eval_code_data_convert():
    import os
    import json
    import pandas as pd

    input_path = []

    for path in input_path:
        dir_name = os.path.dirname(path)
        file_name = os.path.splitext(os.path.basename(path))[0]
        output_file = os.path.join(dir_name, f"{file_name}-mediem.jsonl")

        if path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            records = data if isinstance(data, list) else [data]
        
        elif path.endswith(".parquet"):
            df = pd.read_parquet(path)
            if "subset" in df.columns:
                df = df[~df["subset"].isin(["Package", "Docs", "Prefill"])]
            records = df.to_dict(orient="records")
        else:
            print(f"Unknown file type: {path}")
            continue

        if "openai_humaneval" in path.lower():
            dataset_type = "openai"
        elif "kodcode" in path.lower():
            dataset_type = "kodcode"
        elif "mbpp" in path.lower():
            dataset_type = "mbpp"
        else:
            dataset_type = "other"

        with open(output_file, "w", encoding="utf-8") as out_f:
            for rec in records:
                prompt_text = rec.get("prompt") or rec.get("question")
                test_type = "assert"
                test_code = rec.get("test") or rec.get("test_list")
                test_import = rec.get("test_imports", "")
                solution = rec.get("r1_solution") or rec.get("canonical_solution") or rec.get("code")
                input_len = len(tokenizer(prompt_text).input_ids)
                if input_len > 4096 - 256:
                    continue

                if dataset_type == "openai":
                    func_name = rec.get("entry_point")
                    def_index = test_code.find("def ")
                    test_code = test_code[def_index:]

                elif dataset_type == "kodcode":
                    try:
                        func_name = rec.get("test_info", [{}])[0].get("function_name", "")
                        test_import, test_code = extract_test_functions(test_code)
                        test_import = [test_import]
                        prompt_text = "Solve the following code problem step by step, and provide the complete code at the end.\n" + prompt_text
                        if test_code == []:
                            continue
                    except Exception:
                        func_name = ""

                elif dataset_type == "mbpp":
                    code_field = rec.get("code", "")
                    if isinstance(code_field, str) and "def " in code_field:
                        func_name = code_field.split("def ", 1)[1].split("(", 1)[0].strip()
                    else:
                        func_name = ""
                else:
                    func_name = ""
                
                if isinstance(test_code, str):
                    if test_code.strip() == "":
                        continue
                    data = [{"source": dataset_type, "test_type": test_type, "test_code": test_code, "test_import": test_import, "func_name": func_name}]
                    jsonl_item = {
                        "prompt": [
                            {"role": "user", "content": prompt_text}
                        ],
                        "label": json.dumps(data, ensure_ascii=False),
                        "solution": solution
                    }
                else:
                    skip_flag = False
                    for tc in test_code:
                        if isinstance(tc, str) and tc.strip() == "":
                            skip_flag = True
                            break
                    if skip_flag:
                        continue
                    
                    data = [{"source": dataset_type, "test_type": test_type, "test_code": tc, "test_import": test_import, "func_name": func_name} for tc in test_code]
                    jsonl_item = {
                        "prompt": [
                            {"role": "user", "content": prompt_text}
                        ],
                        "label": json.dumps(data, ensure_ascii=False),
                        "solution": solution
                    }
                out_f.write(json.dumps(jsonl_item, ensure_ascii=False) + "\n")

        print(f"Finishing transportation: {output_file}")


import re
def extract_test_functions(test_code: str):
    lines = test_code.strip().split("\n")

    filtered_lines = []
    for line in lines:
        if line.strip().startswith("from solution import"):
            continue
        if line.strip().startswith("import pytest"):
            continue
        filtered_lines.append(line)

    code = "\n".join(filtered_lines)

    first_def_match = re.search(r"^def\s+\w+\s*\(.*\):", code, flags=re.MULTILINE)

    if first_def_match:
        import_part = code[:first_def_match.start()].strip()
        func_part = code[first_def_match.start():]
    else:
        import_part = code.strip()
        func_part = ""

    matches = list(re.finditer(r"^def\s+\w+\s*\(.*\):", code, flags=re.MULTILINE))
    result = []
    for i, match in enumerate(matches):
        start_index = match.end()
        if i + 1 < len(matches):
            end_index = matches[i + 1].start()
        else:
            end_index = len(code)
        func_code = code[start_index:end_index]
        clean_code = textwrap.dedent(func_code)
        if "capsys" in clean_code or "capfd" in clean_code or "pytest" in clean_code:
            continue
        if "assert" in clean_code:
            result.append(clean_code)

    return import_part, result


if __name__=="__main__":
    # dataset_list = [["KodCode-V1-SFT-R1", 1, 0]]
    # gen_datasets(dataset_list)

    # output_file = ""
    # check_dataset(output_file)

    # calc_dataset()

    # data_merge()

    # final_dataset_gen()

    eval_code_data_convert()

