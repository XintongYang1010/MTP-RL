import asyncio
import json

import aiohttp
from aiohttp import ClientError, ClientTimeout
import traceback

from .google_search import google_search
from .mcp_client import mcp_call_tool
from .sandbox import get_run_sandbox_limited


def parse_arguments(json_value, force_dict=True):
    try:
        parsed_value = json.loads(json_value)
        return parsed_value, isinstance(parsed_value, dict) if force_dict else True
    except:
        return json_value, False


def get_argument_type(func_name: str, arg_key: str, defined_tools: list):
    name2tool = {tool["name"]: tool for tool in defined_tools}
    if func_name not in name2tool:
        return None
    tool = name2tool[func_name]
    if arg_key not in tool["parameters"].get("properties", {}):
        return None
    if "type" in tool["parameters"]["properties"][arg_key]:
        return tool["parameters"]["properties"][arg_key]["type"]
    elif "anyOf" in tool["parameters"]["properties"][arg_key]:
        types = []
        for x in tool["parameters"]["properties"][arg_key]["anyOf"]:
            if "type" in x:
                types.append(x["type"])
        return types
    return "Any"


def check_tool_call(tool_call, defined_tools):
    func_name2arguments = {tool["name"]: tool["parameters"] for tool in defined_tools}
    func_name = tool_call["name"]
    arguments = tool_call["arguments"]

    if func_name not in func_name2arguments:
        return False, f'Undefined function "{func_name}". Only use function in {list(func_name2arguments.keys())}'
    defined_arguments = func_name2arguments[func_name].get("properties", {})
    required_arg_names = func_name2arguments[func_name].get("required", [])
    for arg_name in arguments:
        if arg_name not in defined_arguments:
            return (
                False,
                f'Undefined argument "{arg_name}" for functinon "{func_name}". Allowed arguments: "{list(defined_arguments.keys())}"',
            )
    for arg_name in required_arg_names:
        if arg_name not in arguments:
            return False, f'Missing required argument "{arg_name}" for functinon "{func_name}"'

    return True, None


def get_str_output(tool_call_output):
    if isinstance(tool_call_output, str):
        return tool_call_output
    else:
        try:
            str_output = json.dumps(tool_call_output, ensure_ascii=False)
        except:
            str_output = str(tool_call_output)
        return str_output

remote_env_sem = None
remote_env_client = None
remote_env_max_proc = 2400

async def run_tool(args, tool_call, defined_tools=[], remote_env_info=None, need_check=True):
    assert tool_call["session_id"] is not None and tool_call["tool_call_id"] is not None, tool_call
    parsed_arguments, is_good_json = parse_arguments(tool_call["arguments"])
    assert is_good_json, tool_call
    tool_call["arguments"] = parsed_arguments
    tool_call["remote_env_info"] = remote_env_info

    is_valid = True
    tool_output = {
        "session_id": tool_call["session_id"],
        "tool_call_id": tool_call["tool_call_id"],
    }
    if need_check:
        is_valid, error_message = check_tool_call(tool_call, defined_tools)
        if not is_valid:
            tool_output["output"] = {"erorr": error_message}

    if is_valid:
        if remote_env_info is not None and "url" in remote_env_info:
            global remote_env_sem, remote_env_client
            if remote_env_sem is None:
                remote_env_sem = asyncio.Semaphore(remote_env_max_proc)
            if remote_env_client is None:
                connector = aiohttp.TCPConnector(limit=remote_env_max_proc + 100)
                remote_env_client = aiohttp.ClientSession(connector=connector)
            url = remote_env_info["url"]
            retries = 0
            timeout = ClientTimeout(total=args.tool_timeout)
            while retries < args.tool_max_retry:
                try:
                    async with remote_env_sem:
                        async with remote_env_client.post(url, json=tool_call, timeout=timeout) as resp:
                            try:
                                result = await resp.json()
                                tool_output.update(result)
                                break  
                            except Exception:
                                text = await resp.text()
                                tool_output["output"] = text
                                break  
                except Exception as e:
                    # traceback.print_exc()
                    retries += 1
                    if retries == args.tool_max_retry:
                        print(f"Failed after {args.tool_max_retry} retries: {str(e)}")
                        tool_output["output"] = f"Connection error after {args.tool_max_retry} retries {type(e).__name__}: {str(e)}"
                        break
                    print(f"Retry {retries}/{args.tool_max_retry} due to connection error {type(e).__name__}: {str(e)}\tTool Call: {tool_call['name']}")
                    await asyncio.sleep(1)

        else:
            result = await run_default_tool(args, tool_call)
            tool_output.update(result)

    assert "output" in tool_output, tool_output
    tool_output["output"] = get_str_output(tool_output["output"])
    return tool_output


async def run_default_tool(args, tool_call):
    # TODO: format output
    network_params = {
        "http_proxy": args.http_proxy,
        "sandbox_api_key": args.sandbox_api_key,
        "google_search_api_key": args.google_search_api_key,
        "mcp_url": args.mcp_url,
    }
    try:
        func_name = tool_call["name"]
        arguments = tool_call["arguments"]
        if func_name == "google_search":
            output = await google_search(
                query=arguments["query"],
                top_k=arguments.get("top_k", 5),
                gl=arguments.get("gl", "us"),
                hl=arguments.get("hl", "en"),
                timeout=arguments.get("timeout", 60),
                api_key=network_params.get("google_search_api_key", None),
                proxy=network_params.get("http_proxy", None),
            )
            result = {"output": output}
        elif func_name == "python_sandbox":
            num_engines = args.rollout_num_gpus // args.rollout_num_gpus_per_engine
            num_sandboxes_per_engine = args.num_sandboxes // num_engines
            output = await get_run_sandbox_limited(num_sandboxes_per_engine)(
                code=arguments["code"],
                api_key=network_params.get("sandbox_api_key", None),
                proxy=network_params.get("http_proxy", None),
            )
            result = {"output": output}
        elif network_params is not None and network_params.get("mcp_url", None):
            output = await mcp_call_tool(
                server_url=network_params["mcp_url"][func_name],
                tool_name=func_name,
                arguments=arguments,
            )
            result = {"output": output}
        else:
            raise ValueError(f"Unknown default tool: {func_name}")
    except Exception as e:
        result = {"output": {"error": str(e)}}
    return result


async def get_next_user_message(args, session_id, history, remote_env_info, max_retries=10):
    assert session_id is not None
    data = {
        'session_id': session_id,
        'history': history,
        'remote_env_info': remote_env_info,
    }
    if remote_env_info is not None and 'url' in remote_env_info:
        url = remote_env_info['url'] + '/get_next_user_message'
        retries = 0
        while retries < max_retries:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(url, json=data) as resp:
                        try:
                            user_message = await resp.json()
                            return user_message
                        except Exception as e:
                            text = await resp.text()
                            if retries == max_retries - 1:  # 最后一次重试失败
                                return {
                                    "role": "user", 
                                    "content": json.dumps({'error': f"Failed to parse response: {text}"}, ensure_ascii=False),
                                    "end_session": True  # 解析失败时结束会话
                                }
            except ClientError as e:
                retries += 1
                if retries == max_retries:
                    print(f"Failed to get next user message after {max_retries} retries: {str(e)}")
                    return {
                        "role": "user",
                        "content": json.dumps({'error': f"Connection error after {max_retries} retries: {str(e)}"}, ensure_ascii=False),
                        "end_session": True  # 连接失败时结束会话
                    }
                print(f"【Get Next User Message】Retry {retries}/{max_retries} due to connection error: {str(e)}.")
                await asyncio.sleep(1)
    else:
        raise NotImplementedError()

if __name__ == "__main__":
    tool_call = {
        "session_id": "1",
        "tool_call_id": "1",
        "name": "get_weather",
        "arguments": {"city": "北京"},
    }
    tool_call["arguments"] = json.dumps(tool_call["arguments"], ensure_ascii=False)
    remote_env_info = {
        "url": "http://10.188.93.170:8848",
    }
    result = asyncio.run(run_tool(args=None, tool_call=tool_call, need_check=False, remote_env_info=remote_env_info))
    print(result)
