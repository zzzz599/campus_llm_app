# -*- coding: utf-8 -*-
"""驱动本机 Edge 操作校园平台，按功能区块截取界面图。

前置条件：
    1. 后端已启动，默认监听 http://127.0.0.1:8000（python app/main.py）；
    2. 已安装 playwright 包（pip install playwright），并使用本机 Microsoft Edge，
       无需额外下载浏览器内核。

产物写入 docs/screenshots/。审核记录保存在服务进程内存中，重启后清空。
"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"

AD_TEXT = "第三章课后题资料免费领，加微信 138xxxx1234"
NORMAL_TEXT = "今晚七点图书馆三楼一起自习，有空的同学欢迎来讨论高数题"


async def run(base_url: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    page_errors: list[str] = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="msedge", headless=True)
        page = await browser.new_page(
            viewport={"width": 1440, "height": 1000},
            device_scale_factor=2,
        )
        page.on("pageerror", lambda e: page_errors.append(str(e)))

        await page.goto(base_url, wait_until="networkidle")
        await page.wait_for_selector("#stat")

        sections = page.locator("main section")
        identity_sec = sections.nth(0)
        publish_sec = sections.nth(1)
        rec_sec = sections.nth(2)
        log_sec = sections.nth(3)

        async def save(locator, name: str) -> None:
            await locator.scroll_into_view_if_needed()
            await page.wait_for_timeout(300)
            await locator.screenshot(path=str(OUT / name))
            print("saved", name)

        # 01 已读满用户：全站热门兜底
        await page.fill("#uid", "u0001")
        await identity_sec.get_by_role("button", name="进入社群").click()
        await page.wait_for_selector("#recs .card")
        # u0001 候选已读满，走热门补位；同时等待结构化依据行 .evline 渲染完成。
        await page.wait_for_function(
            "(() => { const b = document.querySelector('#recs');"
            "return b && b.querySelectorAll('.evline').length > 0 &&"
            " b.innerText.includes('热门'); })()"
        )
        await save(rec_sec, "01_login_fallback.png")

        # 03 违规内容拦截与证据
        await page.fill("#txt", AD_TEXT)
        await publish_sec.get_by_role("button", name="发布").click()
        await page.wait_for_function(
            "document.querySelector('#auditBox').innerText.includes('已拦截')"
        )
        await save(publish_sec, "03_audit_block.png")

        # 再发布一条正常内容，使审核记录同时包含放行与拦截
        await page.fill("#txt", NORMAL_TEXT)
        await publish_sec.get_by_role("button", name="发布").click()
        await page.wait_for_function(
            "document.querySelector('#auditBox').innerText.includes('已发布')"
        )

        # 04 审核记录表
        await page.wait_for_selector("#logs tr")
        await save(log_sec, "04_audit_records.png")

        # 02 未读满用户：个性化推荐
        await page.fill("#uid", "u0012")
        await identity_sec.get_by_role("button", name="进入社群").click()
        # u0012 以物品协同过滤近邻为主，依据行展示“相似度”。
        await page.wait_for_function(
            "(() => { const b = document.querySelector('#recs');"
            "return b && b.querySelectorAll('.evline').length > 0 &&"
            " b.innerText.includes('相似度'); })()"
        )
        await save(rec_sec, "02_personalized.png")

        # 05 异常态：不存在的用户触发推荐区错误提示
        await page.fill("#uid", "u9999")
        await rec_sec.get_by_role("button", name="刷新推荐").click()
        await page.wait_for_selector("#recs .muted")
        await save(rec_sec, "05_error_state.png")

        await browser.close()

    if page_errors:
        print("PAGE_ERRORS:")
        for err in page_errors:
            print(err)
        raise SystemExit(1)

    print("DONE ->", OUT)


def main() -> None:
    ap = argparse.ArgumentParser(description="截取平台关键状态界面图")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    asyncio.run(run(args.base_url))


if __name__ == "__main__":
    main()
