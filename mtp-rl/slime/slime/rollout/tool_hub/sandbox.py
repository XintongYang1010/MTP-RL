import asyncio
from typing import Any, Dict, Optional

import aiohttp

async def run_sandbox(
    code: str, api_key: str, timeout_secs: int = 120, proxy: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    url = ""
    headers = {"Model": "research-sandbox-micro", "Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"code": code, "timeout_secs": timeout_secs, "lang": "python3"}
    session_kwargs = {}
    if proxy:
        session_kwargs["proxy"] = proxy
    async with aiohttp.ClientSession(**session_kwargs) as session:
        async with session.post(url, headers=headers, json=payload, ssl=False) as response:
            response.raise_for_status()
            return await response.json()


global_run_sandbox_limited = None

def get_run_sandbox_limited(num_concurrent: int):
    global global_run_sandbox_limited

    if global_run_sandbox_limited is None:
        _sandbox_semaphore = asyncio.Semaphore(num_concurrent)

        async def run_sandbox_limited(
            code: str, api_key: str, timeout_secs: int = 60, proxy: Optional[str] = None
        ) -> Optional[Dict[str, Any]]:
            async with _sandbox_semaphore:
                return await run_sandbox(code, api_key, timeout_secs, proxy)

        global_run_sandbox_limited = run_sandbox_limited

    return global_run_sandbox_limited

