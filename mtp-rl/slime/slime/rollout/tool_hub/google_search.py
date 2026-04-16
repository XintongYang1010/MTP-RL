import asyncio
import os

import aiohttp


async def google_search(query, top_k=5, gl="us", hl="en", timeout: int = 60, api_key=None, proxy=None):
    timeout_obj = aiohttp.ClientTimeout(total=timeout)
    session_kwargs = {}
    if proxy:
        session_kwargs["proxy"] = proxy
    async with aiohttp.ClientSession(**session_kwargs) as session:
        async with session.post(
            "https://google.serper.dev/search",
            json={
                "q": query,
                "num": top_k,
                "gl": gl,
                "hl": hl,
            },
            headers={
                "Content-Type": "application/json",
                "X-API-KEY": api_key,
            },
            timeout=timeout_obj,
        ) as resp:
            resp.raise_for_status()
            response = await resp.json()
            results = []
            for item in response.get("organic", []):
                result = {
                    "title": item.get("title", ""),
                    "link": item.get("link", ""),
                    "snippet": item.get("snippet", ""),
                }
                results.append(result)
            return results


if __name__ == "__main__":
    import os

    results = asyncio.run(
        google_search(
            "number of acts Pelléas et Mélisande Debussy",
            top_k=5,
            api_key=os.environ.get("SERPER_API_KEY"),
            proxy=os.environ.get("https_proxy") or os.environ.get("http_proxy"),
        )
    )
    print(results)
