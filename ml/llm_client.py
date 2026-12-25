"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

支持后端:
  mock       离线规则实现, 无网络也能跑通全流程(默认)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 开源权重 + 官方 API)
  zhipu      智谱 GLM 系列(GLM-4 / GLM-4-9B 开源权重)
  local      本地 vLLM / Ollama 部署的开源模型(Qwen2.5-7B-Instruct 等)

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_API_KEY=sk-xxx
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

PROFILES = {
    "mock": ("", "mock-rule"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

LABELS = ("normal", "ad", "abuse", "privacy")

EVIDENCE_PAT = re.compile(r"[\u4e00-\u9fa5]{2,8}(?:资料|答案|微信|论文|宿舍|身份证|手机号|住址)")

# mock 判标签用的规则词表；证据抽取也用同一份，保证「证据片段一定含命中词」
LABEL_HINTS = {
    "ad": ("微信", "代写", "刷单", "返利", "代理", "免费领", "出售", "私聊"),
    "abuse": ("脑子", "笑死", "滚", "丢人", "没上过学", "配问"),
    "privacy": ("身份证", "手机号", "住址", "钥匙", "宿舍"),
}


def _rule_label(text):
    """离线规则替身：判定标签（mock 与降级共用同一套规则）。"""
    if any(w in text for w in LABEL_HINTS["ad"]):
        return "ad"
    if any(w in text for w in LABEL_HINTS["abuse"]):
        return "abuse"
    if any(w in text for w in LABEL_HINTS["privacy"]):
        return "privacy"
    return "normal"



def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def extract_evidence(text, label, context=6, max_items=3):
    """从原文中抽取出触发该标签的证据片段（结构化，可直接回原文核对）。

    返回 list[{span, start, end, reason}]，保证 text[start:end] == span。
    - normal：给出「未命中线索」的表态片段，便于界面展示“为什么判为正常”
    - 其他标签：以命中词为中心，左右各取 context 个字
    """
    text = text or ""
    if not text:
        return []

    def _item(st, en, reason):
        st, en = max(0, st), min(len(text), en)
        return {"span": text[st:en], "start": st, "end": en, "reason": reason}

    if label == "normal":
        return [_item(0, min(12, len(text)), "未命中广告/辱骂/隐私线索")]

    hits = [(m.start(), m.end(), m.group(0)) for m in EVIDENCE_PAT.finditer(text)]
    for w in LABEL_HINTS.get(label, ()):          # 词表兜底：短句里常常没有「资料/微信」这类长词
        st = text.find(w)
        if st >= 0:
            hits.append((st, st + len(w), w))
    if not hits:
        # 标签是外部给的、原文里又找不到这类线索词时（比如标注噪声），回退到首段，
        # 保证调用方一定拿到能回原文核对的片段，理由里写明这是兜底
        return [_item(0, min(12, len(text)), "词表未命中，回退首段")]

    # 把重叠的命中窗口合并成一段，避免返回多条互相包含的碎片
    merged = []            # [[start, end, [word, ...]], ...]
    for st, en, word in sorted(hits):
        w0, w1 = max(0, st - context), min(len(text), en + context)
        if merged and w0 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], w1)
            if word not in merged[-1][2]:
                merged[-1][2].append(word)
        else:
            merged.append([w0, w1, [word]])
    return [_item(w0, w1, "命中线索：" + "、".join(words))
            for w0, w1, words in merged[:max_items]]


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        # mock 也必须有自己的一档配置；缺了就会错拿 local 的地址与模型名（见 docs/06 #3）
        default_url, default_model = PROFILES.get(self.backend, PROFILES["mock"])
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.calls = 0
        self.fallback_hits = 0        # 线上失败降级到 mock 的次数

    # ---------- 低层 ----------
    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        if self.backend == "mock":
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        try:
            data = _post_json(f"{self.base_url}/chat/completions", payload, self.api_key)
            return data["choices"][0]["message"]["content"]
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError):
            # 线上模型不可用时自动降级, 保证课堂演示不中断
            self.fallback_hits += 1
            return self._mock(messages)

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0]["content"] if messages else ""
        text = messages[-1]["content"]
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"{m.group(1) if m else '与你关注方向相近'}，因此为你推荐。"
        return json.dumps({"label": _rule_label(text), "confidence": 0.62})

    # ---------- 业务方法 ----------
    def moderate(self, text, max_attempts=3):
        """输出结构化 JSON：label / confidence / evidence[span,start,end,reason]。

        解析失败重试 max_attempts 次；全部失败则离线降级为规则判定，并标记 degraded。
        """
        hits_before = self.fallback_hits
        last_err = None
        for attempt in range(1, max_attempts + 1):
            try:
                raw = self.chat([
                    {"role": "system", "content": "你是校园社群内容审核员, 只输出 JSON, "
                                                  "字段为 label(normal/ad/abuse/privacy), "
                                                  "confidence(0-1), evidence(原文片段)。"},
                    {"role": "user", "content": text},
                ])
                obj = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
                label = str(obj.get("label", "")).strip().lower()
                if label not in LABELS:
                    raise ValueError(f"label 非法: {label!r}")
                evidence = extract_evidence(text, label)
                if not evidence:
                    raise ValueError("原文中抽不到证据片段")
                return {"label": label,
                        "confidence": round(float(obj.get("confidence", 0.0)), 4),
                        "evidence": evidence,
                        "backend": self.backend,
                        "model": self.model,
                        "degraded": self.fallback_hits > hits_before,
                        "attempts": attempt}
            except (ValueError, KeyError, TypeError) as e:
                last_err = e
                time.sleep(0.2 * attempt)      # 线性递增等待 0.2/0.4/0.6s，避免连续打满后端

        label = _rule_label(text)
        return {"label": label, "confidence": 0.0,
                "evidence": extract_evidence(text, label),
                "backend": "mock", "model": "mock-rule",
                "degraded": True, "attempts": max_attempts,
                "error": f"{type(last_err).__name__}: {last_err}"}

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写成一句面向用户的解释。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')