import asyncio
import json
import os
from concurrent.futures import ProcessPoolExecutor
import sys
import re

from ..tool_hub.distributed_local_python_sandbox import DistributedPythonInterpreter
from ..tool_hub.local_python_sandbox import PythonInterpreter, find_entry_func
from .code_utils import compare_gt_and_stdout, extract_code, get_stripped_lines, load_test_cases, compare_list_float_eq
import aiohttp

_SANDBOX_LIMIT = None
_CODE_RM_POOL = None
_CODE_RM_SEM = None
distributed_sandbox = None

sys.set_int_max_str_digits(100_000)


def get_executor_and_semaphore():
    global _SANDBOX_LIMIT
    global _CODE_RM_POOL
    global _CODE_RM_SEM
    if _CODE_RM_POOL is None:
        _SANDBOX_LIMIT = int(os.getenv("SANDBOX_PER_ACTOR", 16))
        _CODE_RM_POOL = ProcessPoolExecutor(max_workers=_SANDBOX_LIMIT)
        _CODE_RM_SEM = asyncio.Semaphore(_SANDBOX_LIMIT)

    return _CODE_RM_POOL, _CODE_RM_SEM


async def async_code_rule_based_reward(response, label, default_timeout=30, use_lcb_sandbox=False):
    executor, semaphore = get_executor_and_semaphore()
    loop = asyncio.get_running_loop()
    async with semaphore:
        reward_val, msg = await loop.run_in_executor(executor, get_code_rule_based_reward, response, label)
    return reward_val, msg


def get_code_rule_based_reward(response, label, default_timeout=30):
    if "</think>" in response:
        model_solution = response.split("</think>")[-1]
    else:
        return 0, "no thinking token"

    solution_code = extract_code(model_solution)

    if not solution_code:
        return 0, "no solution code"
    if not label:
        return 0, "no label"

    interpreter = PythonInterpreter()
    test_cases = load_test_cases(label)
    if not isinstance(test_cases, list):
        test_cases = [test_cases]

    for test_case in test_cases:
        test_type = test_case["test_type"]
        timeout = test_case.get("timeout", default_timeout)
        if test_type == "callback":
            func_name = test_case["func_name"]
            if isinstance(test_case["input"], str):
                inputs = json.loads(test_case["input"])
            else:
                inputs = test_case["input"]
            exec_out = interpreter(
                code=solution_code, callback={"func_name": func_name, "inputs": inputs}, timeout=timeout
            )

            if exec_out.stderr is not None:
                return 0, f"exec error:{json.dumps(exec_out.stderr ,ensure_ascii=False)}"
            if exec_out.error is not None:
                return 0, f"sandbox error:{json.dumps(exec_out.stderr ,ensure_ascii=False)}"
            if exec_out.stdout == "timeout occured: alarm went off\n":
                return 0, f"timeout error"

            ground_truth = test_case["output"]

            is_eq = ground_truth == exec_out.output
            if not is_eq:
                return 0, f'wrong return g:{test_case["output"]} vs e:{exec_out.output}'

        elif test_type == "input_output":
            inputs = test_case["input"]
            exec_out = interpreter(code=solution_code, stdin=inputs, timeout=timeout)

            if exec_out.stderr is not None:
                return 0, f"exec error:{json.dumps(exec_out.stderr ,ensure_ascii=False)}"
            if exec_out.error is not None:
                return 0, f"sandbox error:{json.dumps(exec_out.stderr ,ensure_ascii=False)}"
            if exec_out.stdout == "timeout occured: alarm went off\n":
                return 0, f"timeout error"

            ground_truth = get_stripped_lines(test_case["output"])
            formated_stdout = get_stripped_lines(exec_out.stdout)
            is_eq = compare_gt_and_stdout(ground_truth, formated_stdout)
            if not is_eq:
                return 0, f'wrong output g:{test_case["output"]} vs e:{exec_out.stdout}'
        else:
            raise NotImplementedError(f"Not supported test type: {test_type}")

    return 1, ""


def get_distributed_sandbox():
    global distributed_sandbox
    if distributed_sandbox is None:
        distributed_sandbox = DistributedPythonInterpreter()
    return distributed_sandbox


async def async_distributed_code_rule_based_reward(response, label, default_timeout=120, use_lcb_sandbox=False):
    # if "</think>" in response:
    #     model_solution = response.split("</think>")[-1]
    # else:
    #     return 0, "no thinking token"
    model_solution = response

    solution_code = extract_code(model_solution)

    if not solution_code:
        return 0, "no solution code"
    if not label:
        return 0, "no label"
    sanbox = get_distributed_sandbox()
    test_cases = load_test_cases(label)
    if not isinstance(test_cases, list):
        test_cases = [test_cases]

    info = ""
    try:
        for test_case in test_cases:
            test_type = test_case["test_type"]
            timeout = test_case.get("timeout", default_timeout)
            if test_type == "callback":
                func_name = test_case["func_name"]
                if isinstance(test_case["input"], str):
                    inputs = json.loads(test_case["input"])
                else:
                    inputs = test_case["input"]

                exec_out = await sanbox(
                    code=solution_code,
                    callback={"func_name": func_name, "inputs": inputs},
                    timeout=timeout,
                    use_lcb_sandbox=use_lcb_sandbox,
                )

                if exec_out.stderr is not None:
                    return 0, f"exec error:{json.dumps(exec_out.stderr ,ensure_ascii=False)}"
                if exec_out.error is not None:
                    return 0, f"sandbox error:{json.dumps(exec_out.stderr ,ensure_ascii=False)}"
                if exec_out.stdout == "timeout occured: alarm went off\n":
                    return 0, f"timeout error"

                ground_truth = test_case["output"]
                try:
                    if ground_truth == exec_out.output:
                        continue
                except:
                    pass

                if isinstance(ground_truth, tuple):
                    ground_truth = list(ground_truth)
                if isinstance(exec_out.output, tuple):
                    exec_out.output = list(exec_out.output)
                if not isinstance(ground_truth, list):
                    ground_truth = [ground_truth]
                if not isinstance(exec_out.output, list):
                    exec_out.output = [exec_out.output]

                try:
                    if len(ground_truth) == len(exec_out.output):
                        all_eq = [gt == out for gt, out in zip(ground_truth, exec_out.output)]
                        if all(all_eq):
                            continue
                except:
                    pass

                all_eq = compare_list_float_eq(ground_truth, exec_out.output)
                if all_eq:
                    continue

                return 0, f'wrong return g:{test_case["output"]} vs e:{exec_out.output}'

            elif test_type == "input_output":
                inputs = test_case["input"]
                exec_out = await sanbox(
                    code=solution_code, stdin=inputs, timeout=timeout, use_lcb_sandbox=use_lcb_sandbox
                )

                if exec_out.stderr is not None:
                    return 0, f"exec error:{json.dumps(exec_out.stderr ,ensure_ascii=False)}"
                if exec_out.error is not None:
                    return 0, f"sandbox error:{json.dumps(exec_out.stderr ,ensure_ascii=False)}"
                if exec_out.stdout == "timeout occured: alarm went off\n":
                    return 0, f"timeout error"

                ground_truth = get_stripped_lines(test_case["output"])
                formated_stdout = get_stripped_lines(exec_out.stdout)
                is_eq = compare_gt_and_stdout(ground_truth, formated_stdout)
                if is_eq:
                    continue

                is_eq = compare_list_float_eq(ground_truth, formated_stdout)
                if is_eq:
                    continue

                return 0, f'wrong output g:{test_case["output"]} vs e:{exec_out.stdout}'

            elif test_type == "assert":
                test_code = test_case["test_code"]
                func_name = test_case["func_name"]
                new_func_name = find_entry_func(solution_code, func_name)
                match = re.search(r"^def\s+([a-zA-Z_]\w*)\s*\(", solution_code, re.MULTILINE)
                if match:
                    new_func_name = match.group(1)

                if new_func_name != func_name:
                    test_code = test_code.replace(f"{func_name}", f"{new_func_name}")

                from ..tool_hub.sandbox import run_sandbox
                api_key = ""
                proxy = ""

                code = solution_code
                test_import = ""
                for temp_import in test_case["test_import"]:
                    test_import += temp_import + "\n"
                
                test_code = code + "\n" + test_import + "\n" + test_code
                if test_case['source'] == "openai":
                    func_name = test_case["func_name"]
                    test_code = test_code + f"\ncheck({func_name})"
                ou = {"test_code": test_code}

                try:
                    temp_output = await asyncio.wait_for(
                        run_sandbox(code=test_code, api_key=api_key, proxy=proxy),
                        timeout=60
                    )
                except asyncio.TimeoutError:
                    return 0, "Timeout error"

                # judge errors
                if temp_output.get("status") == "interrupted":
                    return 0, "Timed out"
                elif not temp_output.get("events"):
                    if all([line.startswith("import") for line in code.split("\n") if line.strip()]):
                        return 0, "import successful"
                    return 0, "No output"
                elif "ename" in temp_output["events"][0]["data"]:
                    error_text = "Finishing Error: "
                    for text in temp_output["events"]:
                        if "text" in text["data"]:
                            error_text += text["data"]["text"]
                    return 0, "Traceback (most recent call last):\n    " + error_text
                elif temp_output.get("status") == "error":
                    return 0, "error"
                    # result = ""
                    # if "text" in temp_output["events"][0]["data"]:
                    #     result = temp_output["events"][0]["data"]["text"].strip()
                    # elif "variants" in temp_output["events"][0]["data"]:
                    #     result = temp_output["events"][0]["data"]["variants"]["text/plain"].strip()
                    # return {"result": result}

                # if exec_output.stderr is not None:
                #     if re.search(r"NameError: name '(.+?)' is not defined", exec_output.stderr) is not None:
                #         return 0, "function not defined"
                #     else:
                #         return 0, f"[assert] error:{json.dumps(exec_output.stderr ,ensure_ascii=False)}"
                # if exec_output.error is not None:
                #     return 0, f"[assert] error:{json.dumps(exec_output.error ,ensure_ascii=False)}"

            else:
                raise NotImplementedError(f"Not supported test type: {test_type}")
    except Exception as e:
        import traceback
        print("完整堆栈:\n", traceback.format_exc())
        return 0, f"error:{e}"

    if test_type == "assert":
        info = "[assert] True"
    return 1, info


async def async_thinking_reward(args, messages, response):
    url = args.remote_reward_url
    think_parser = re.search(r"<think>(.+?)</think>", response, re.DOTALL)
    if not think_parser:
        return None

    think = think_parser.group(1)
    problem = [m["content"] for m in messages if m["role"] == "user"][-1]

    async with aiohttp.ClientSession() as session:
        async with session.post(url, json={"problem": problem, "think": think}) as resp:
            resp.raise_for_status()
            res = await resp.json()

    return res["score"]
