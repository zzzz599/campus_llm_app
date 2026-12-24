"""前端安全渲染与证据展示测试。

静态断言始终运行：推荐卡片不得通过 innerHTML 拼接后端文本，且必须存在
evidence 渲染逻辑。若本机装有 Playwright 与 Chromium，再用真实浏览器验证
HTML 文本不会被解析为元素、结构化依据可见；否则该部分自动跳过。
"""
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
INDEX = ROOT / "app" / "static" / "index.html"
HTML = INDEX.read_text(encoding="utf-8")


def test_no_innerhtml_concatenation():
    # 禁止给 innerHTML 赋动态值；注释中说明该风险时提到这个词不算违规。
    bad = [ln.strip() for ln in HTML.splitlines()
           if re.search(r"\.innerHTML\s*=", ln) and "${" in ln]
    assert not bad, (
        "仍通过 innerHTML 模板插值拼接后端/用户文本，可能导致存储型 XSS：\n"
        + "\n".join(bad)
    )
    # 改造后页面不应再有任何 innerHTML 赋值（统一走 createElement/textContent）。
    assert not re.search(r"\.innerHTML\s*=", HTML), (
        "仍存在 innerHTML 赋值，应改为安全 DOM 渲染"
    )


def test_evidence_is_rendered():
    assert "evidenceLines" in HTML
    assert "renderRecs" in HTML
    assert "textContent" in HTML
    assert "item_knn" in HTML and "popularity" in HTML and "fresh" in HTML


def test_browser_escapes_html_and_shows_evidence():
    pytest.importorskip("playwright")
    from playwright.sync_api import sync_playwright

    payload = {
        "title": "<img src=x onerror=\"window.__xssFired=1\">正常标题",
        "category": "课程资料",
        "score": 0.81,
        "fallback": False,
        "reason": "与你的偏好同类。",
        "evidence": {
            "basis": "category",
            "category": "课程资料",
            "user_category_interactions": 3,
        },
    }

    with sync_playwright() as p:
        browser = None
        last_exc = None
        # 优先复用系统 Edge，其次用 Playwright 自带 Chromium
        for launch_kwargs in ({"channel": "msedge"}, {}):
            try:
                browser = p.chromium.launch(**launch_kwargs)
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
        if browser is None:
            pytest.skip(f"本机可用浏览器不可用：{last_exc}")

        with browser:
            page = browser.new_page()
            page.goto(INDEX.as_uri())
            page.evaluate("(x) => renderRecs([x])", payload)

            assert page.evaluate("window.__xssFired") is None
            # 恶意字符串只能作为纯文本存在，不能生成 img 元素
            assert page.locator("#recs img").count() == 0
            title = page.locator("#recs .t").first.text_content()
            assert "<img src=x" in title
            ev_text = page.locator("#recs .ev").first.text_content()
            assert "课程资料" in ev_text and "3 次" in ev_text
