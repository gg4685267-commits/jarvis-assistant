"""Probe which search endpoint and selector actually return results today."""

import asyncio
from urllib.parse import quote_plus

from playwright.async_api import async_playwright

QUERY = quote_plus("python programming language")

ENDPOINTS = [
    ("ddg-html", f"https://duckduckgo.com/html/?q={QUERY}"),
    ("ddg-lite", f"https://lite.duckduckgo.com/lite/?q={QUERY}"),
    ("bing", f"https://www.bing.com/search?q={QUERY}"),
]

SELECTORS = [
    "a.result__a",
    "a.result-link",
    "h2 > a",
    "#links a[href]",
    ".b_algo h2 a",
    "a[href^='http']",
]


async def main() -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()

        for label, url in ENDPOINTS:
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=25000)
            except Exception as e:
                print(f"{label:10} LOAD FAILED: {str(e)[:70]}")
                continue

            title = await page.title()
            body = (await page.evaluate("() => document.body.innerText"))[:80]
            print(f"\n{label:10} title={title[:45]!r}")
            print(f"{'':10} body={body.replace(chr(10), ' ')!r}")

            for selector in SELECTORS:
                try:
                    count = await page.evaluate(
                        "(s) => document.querySelectorAll(s).length", selector
                    )
                except Exception:
                    count = -1
                if count:
                    sample = await page.evaluate(
                        """(s) => {
                            const el = document.querySelector(s);
                            return el ? (el.textContent || '').trim().slice(0, 50) : null;
                        }""",
                        selector,
                    )
                    print(f"{'':10}   {selector:22} n={count:<4} {sample!r}")

        await browser.close()


asyncio.run(main())
