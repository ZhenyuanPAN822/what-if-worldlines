# -*- coding: utf-8 -*-
"""世界线分支引擎 v4 —— 真实主干 + 递归 A/B 决策树（软层数 + 早停）

结构（对应「神圣时间线」）：
  - 主干 = 真实事件链（events 真实聊天原文，is_main=True，无 A/B，因为是事实）
  - AI 从 N 个真实节点里挑 K 个「最关键转折点」做 fork
  - 每个 fork 点长出一棵**递归 A/B 决策树**：每一层主人公都有两种「强烈对立」的说法，
    对方按人设回应，再往下每个节点继续 A/B……
  - 软层数 soft_depth（默认 5）是节奏目标，不是硬指标；浮动 soft_float（默认 3），
    硬顶 = soft_depth + soft_float，到顶强制收束。
  - 每条枝**深浅不一**，靠三态早停收尾（关键，否则退化成齐刷刷的决策树）：
      success（goal_achieved）/ fail（confidence_cannot_achieve ≥ 90）/ cutoff（到硬顶）
  - 两种模式：confidence（90% 软层）/ fixed（固定层）

断点续跑：每个 fork 点跑完写盘 + 记 forks_done；崩溃重启跳过已完成的 fork 点。
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from openai import AsyncOpenAI

from .config import (
    OPENAI_API_KEY, OPENAI_BASE_URL, LLM_MODEL, OUTPUT_DIR,
    CONFIDENCE_THRESHOLD, SOFT_DEPTH_DEFAULT, SOFT_FLOAT_DEFAULT,
    FIXED_DEPTH_DEFAULT, FORK_COUNT_DEFAULT, BRANCH_CONCURRENCY,
    MODE_DEFAULT, SUCCESS_CCA_MAX, SUCCESS_MIN_LAYER,
)
from .llm import LlmCfg, default_cfg

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


@dataclass
class Node:
    id: str
    kind: str = "real"               # real(真实主干) | hypo(假设分支) | ending(结局)
    is_main: bool = False            # 真实主干
    is_fork_point: bool = False      # 真实主干上被选中做分叉的点
    event_id: int | None = None
    event_name: str = ""
    event_date: str = ""
    event_summary: str = ""           # 大白话总结：当时发生了什么
    main_index: int | None = None    # 真实主干上的序号 0..N-1
    layer: int = 1                   # 分支层：真实点=1，第一组 A/B=2，依次递增
    option: str = ""                 # 假设分支选项标记 A/B
    attitude: str = ""               # 该选项的态度标签
    user_text: str = ""              # 假设：主人公说的话
    partner_response: str = ""       # 假设：对方回应
    beat: str = ""                   # 这一步关系发生了什么（≤8字）
    real_user: str = ""              # 真实主干：真实聊天原文（主人公）
    real_partner: str = ""           # 真实主干：真实聊天原文（对方）
    success_pct: int | None = None   # 100 - confidence_cannot_achieve
    confidence_cannot_achieve: int | None = None
    reasoning: str = ""
    ending_type: str = ""            # success | fail | cutoff
    ending_name: str = ""
    children: list = field(default_factory=list)


class WorldlineEngine:
    def __init__(self, persona_user, persona_partner, events, goal="建立恋爱关系",
                 user_name="", partner_name="",
                 fork_count=FORK_COUNT_DEFAULT, mode=MODE_DEFAULT,
                 soft_depth=SOFT_DEPTH_DEFAULT, soft_float=SOFT_FLOAT_DEFAULT,
                 fixed_depth=FIXED_DEPTH_DEFAULT,
                 confidence_threshold=CONFIDENCE_THRESHOLD,
                 success_cca_max=SUCCESS_CCA_MAX, success_min_layer=SUCCESS_MIN_LAYER,
                 concurrency=BRANCH_CONCURRENCY, output_dir=None,
                 llm_cfg: LlmCfg | None = None, **_):
        self.pu = persona_user
        self.pp = persona_partner
        self.events = events
        self.goal = goal
        self.user_name = user_name
        self.partner_name = partner_name
        self.fork_count = fork_count
        self.mode = mode
        self.soft_depth = soft_depth
        self.soft_float = soft_float
        self.fixed_depth = fixed_depth
        self.threshold = confidence_threshold
        self.success_cca_max = success_cca_max
        self.success_min_layer = success_min_layer
        self.ceiling = fixed_depth if mode == "fixed" else soft_depth + soft_float
        self.output_dir = Path(output_dir or OUTPUT_DIR / "worldlines")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.llm_cfg = llm_cfg or default_cfg()
        self.client = self.llm_cfg.make_client()
        self._sem = asyncio.Semaphore(max(1, concurrency))
        self._n = 0
        self.root: Node | None = None
        self.all_nodes: list[Node] = []
        self._main_nodes: list[Node] = []
        self._fork_ids: list[int] = []
        self._forks_done: set[int] = set()
        self._prog = self.output_dir / "_progress.json"
        self._tree_f = self.output_dir / "worldline_tree.json"

    def _new(self, **kw) -> Node:
        self._n += 1
        node = Node(id=f"wl{self._n:04d}", **kw)
        self.all_nodes.append(node)
        return node

    # ── LLM ──────────────────────────────────────────────
    async def _call(self, system: str, user: str, temperature=0.5, max_tokens=900) -> dict:
        try:
            async with self._sem:
                r = await self.client.chat.completions.create(
                    model=self.llm_cfg.model,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}],
                    temperature=temperature, max_tokens=max_tokens)
            return self._json(r.choices[0].message.content or "")
        except Exception as e:
            print(f"  LLM error: {type(e).__name__}: {e}")
            return {}

    def _json(self, t: str) -> dict:
        t = t.strip()
        if t.startswith("```"):
            t = re.sub(r"^```\w*\n?", "", t)
            t = re.sub(r"\n?```$", "", t)
        try:
            return json.loads(t)
        except Exception:
            a, b = t.find("{"), t.rfind("}")
            if a >= 0 and b > a:
                try:
                    return json.loads(t[a:b + 1])
                except Exception:
                    pass
        return {}

    def _persona(self, p: dict, name: str) -> str:
        p = p or {}
        s = p.get("speech_style", {}); e = p.get("emotion_patterns", {}); a = p.get("attachment_style", {})
        return (f"[{name}] 口头禅:{','.join(s.get('catchphrases', [])[:5])} | 风格:{s.get('msg_length','')},{s.get('emoji_style','')} "
                f"| 依恋:{a.get('type','?')} | 生气:{e.get('anger_pattern','')} 开心:{e.get('happy_pattern','')}")

    def _personas_block(self) -> str:
        return (f"主人公 {self._persona(self.pu, self.user_name)}\n"
                f"对方 {self._persona(self.pp, self.partner_name)}")

    def _evidence(self, event: dict, who: str) -> str:
        for ev in event.get("evidence", []):
            if ev.get("speaker") == who:
                return ev.get("text", "")
        return ""

    def _progress_line(self, layer: int) -> str:
        if self.mode == "fixed":
            return (f"当前第 {layer} 层，固定共 {self.ceiling} 层。还剩 {max(0, self.ceiling - layer)} 层，"
                    f"到第 {self.ceiling} 层须收尾。")
        rem = self.soft_depth - layer
        if rem > 0:
            return (f"当前第 {layer} 层，软目标约 {self.soft_depth} 层（可浮动 ±{self.soft_float}）。"
                    f"离软目标还剩约 {rem} 层，可自然铺陈、别急着收尾。")
        return (f"当前第 {layer} 层，已到/超过软目标 {self.soft_depth} 层（硬顶 {self.ceiling}）。"
                f"请尽快把剧情推向一个明确结局。")

    # ── 生成 A/B 选项（含对方回应）──────────────────────────
    async def _gen_options(self, current_node: str, history: str, layer: int) -> list[dict]:
        tmpl = (PROMPTS_DIR / "worldline_branch.txt").read_text(encoding="utf-8")
        prompt = tmpl.format(
            goal=self.goal, personas=self._personas_block(),
            user_name=self.user_name, partner_name=self.partner_name,
            current_node=current_node, history=history or "（这是分叉的第一步）",
            progress=self._progress_line(layer))
        r = await self._call("你是关系模拟分析师。中文输出，JSON key 用英文。",
                             prompt, temperature=0.85, max_tokens=900)
        opts = r.get("options", [])
        clean = []
        for i, o in enumerate(opts[:2]):
            clean.append({
                "id": o.get("id") or ("A" if i == 0 else "B"),
                "text": o.get("text", ""),
                "attitude": o.get("attitude", ""),
                "partner_response": o.get("partner_response", "") or "……",
                "beat": o.get("beat", ""),
            })
        if not clean:
            clean = [{"id": "A", "text": "（更强烈进攻）", "attitude": "进攻", "partner_response": "……", "beat": ""},
                     {"id": "B", "text": "（彻底抽离）", "attitude": "抽离", "partner_response": "……", "beat": ""}]
        return clean[:2]

    # ── 判定走向（90% / goal_achieved）──────────────────────
    async def _judge(self, history: str, layer: int) -> dict:
        tmpl = (PROMPTS_DIR / "confidence_judge.txt").read_text(encoding="utf-8")
        prompt = tmpl.format(
            goal=self.goal, persona_summary=self._personas_block(),
            user_name=self.user_name, partner_name=self.partner_name,
            worldline_history=history, progress=self._progress_line(layer))
        return await self._call("你是关系走向评估分析师。中文输出 JSON。",
                                prompt, temperature=0.3, max_tokens=500)

    def _mk_ending(self, layer: int, etype: str, name: str, reasoning: str = "") -> Node:
        return self._new(kind="ending", layer=layer, ending_type=etype,
                         ending_name=name, reasoning=reasoning)

    # ── 递归演化一个假设节点 ────────────────────────────────
    async def _expand(self, node: Node, history: list[str], layer: int):
        """node 已带 user_text/partner_response；先判定，再决定收尾 or 继续 A/B。"""
        hist_text = "\n".join(history[-12:])
        j = await self._judge(hist_text, layer)
        cca = j.get("confidence_cannot_achieve", 50)
        try:
            cca = int(cca)
        except Exception:
            cca = 50
        node.confidence_cannot_achieve = cca
        node.success_pct = max(0, 100 - cca)
        node.reasoning = j.get("reasoning", "")
        name = j.get("ending_name", "")
        achieved = bool(j.get("goal_achieved", False))

        # 三态早停（关键：制造深浅不一，避免齐刷刷同层）
        # 兜底名只是 fail-safe；真正的命名权交给 LLM judge（基于 goal 上下文起名）
        if cca >= self.threshold:                       # 明显走不下去 → 告吹
            node.children.append(self._mk_ending(layer + 1, "fail", name or "未能达成", node.reasoning))
            return
        if achieved or (cca <= self.success_cca_max and layer >= self.success_min_layer):  # 明显达成 → 成功
            node.children.append(self._mk_ending(layer + 1, "success", name or "走到一起", node.reasoning))
            return
        if layer >= self.ceiling:                       # 悬而未决，到顶收束
            node.children.append(self._mk_ending(layer + 1, "cutoff", name or "悬而未决", node.reasoning))
            return

        # 继续分叉
        cur = f"（延续上面的假设对话，{self.user_name} 面临下一步选择）"
        opts = await self._gen_options(cur, hist_text, layer)
        coros = []
        for opt in opts:
            child = self._new(kind="hypo", layer=layer + 1, option=opt["id"],
                              attitude=opt["attitude"], event_id=node.event_id,
                              event_name=node.event_name, event_date=node.event_date,
                              user_text=opt["text"], partner_response=opt["partner_response"],
                              beat=opt["beat"])
            node.children.append(child)
            h2 = history + [f"{self.user_name}: {child.user_text}",
                            f"{self.partner_name}: {child.partner_response}"]
            coros.append(self._expand(child, h2, layer + 1))
        await asyncio.gather(*coros)

    # ── 在一个真实事件点长出决策树 ──────────────────────────
    async def _build_branch_tree(self, real_node: Node, event: dict):
        real_node.is_fork_point = True
        evid = [f"{ev.get('speaker','?')}: {ev.get('text','?')}" for ev in event.get("evidence", [])[:4]]
        cur = (f"真实事件：{event.get('name','')}（{event.get('date','')}）\n"
               f"真实发生的对话:\n" + "\n".join(f"  {e}" for e in evid) +
               f"\n\n设想 {self.user_name} 当时换一种回应。")
        opts = await self._gen_options(cur, "", layer=1)
        coros = []
        for opt in opts:
            child = self._new(kind="hypo", layer=2, option=opt["id"], attitude=opt["attitude"],
                              event_id=real_node.event_id,
                              event_name=f"如果·{real_node.event_name}",
                              event_date=real_node.event_date,
                              user_text=opt["text"], partner_response=opt["partner_response"],
                              beat=opt["beat"])
            real_node.children.append(child)
            h = evid + [f"{self.user_name}: {child.user_text}",
                        f"{self.partner_name}: {child.partner_response}"]
            coros.append(self._expand(child, h, layer=2))
        await asyncio.gather(*coros)

    # ── 选 K 个 fork 点 ─────────────────────────────────────
    async def _select_fork_points(self, k: int) -> list[int]:
        all_ids = [e.get("id") for e in self.events]
        if k >= len(self.events):
            return all_ids
        listing = "\n".join(
            f"{e.get('id')}. {e.get('name','')}（{e.get('date','')}）"
            f"{str(e.get('significance',''))[:40]}" for e in self.events)
        prompt = (f"以下是一段关系的 {len(self.events)} 个真实关键节点。终极目标：{self.goal}。\n{listing}\n\n"
                  f"请挑出其中**最关键的 {k} 个转折点**——最值得做\"如果当时换种说法\"假设、"
                  f"最可能改变关系走向的节点。只输出 JSON：{{\"fork_ids\": [节点编号,...]}}")
        r = await self._call("你是资深关系分析师。", prompt, temperature=0.3, max_tokens=300)
        ids = [i for i in (r.get("fork_ids") or []) if i in all_ids][:k]
        if len(ids) < k:  # 兜底：均匀补足
            step = max(1, len(all_ids) // k)
            for i in all_ids[::step]:
                if i not in ids:
                    ids.append(i)
                if len(ids) >= k:
                    break
        return ids[:k]

    # ── 主流程 ──────────────────────────────────────────────
    async def run(self) -> Node:
        resumed = self._try_resume()
        if not resumed:
            self._build_backbone()
            self._fork_ids = await self._select_fork_points(self.fork_count)
            self._save()
        print(f"\n[Worldline v4] 模式={self.mode} 真实主干 {len(self._main_nodes)} 点，"
              f"fork {len(self._fork_ids)} 点：{self._fork_ids}，"
              f"软层 {self.soft_depth}±{self.soft_float}（硬顶 {self.ceiling}），并发 {self._sem._value}")

        by_id = {n.event_id: n for n in self._main_nodes}
        ev_by_id = {e.get("id"): e for e in self.events}
        todo = [fid for fid in self._fork_ids if fid not in self._forks_done]
        for n, fid in enumerate(todo, 1):
            rn = by_id.get(fid)
            ev = ev_by_id.get(fid)
            if not rn or not ev:
                continue
            print(f"\n-- fork {n}/{len(todo)} (event {fid}: {rn.event_name}) → 长决策树 --")
            await self._build_branch_tree(rn, ev)
            self._forks_done.add(fid)
            self._save_progress("running", len(self._forks_done))
            self._save()
            print(f"   完成，累计 {len(self.all_nodes)} 节点")

        self._save_progress("completed", len(self._forks_done))
        self._save()
        print(f"\n[Done] {len(self.all_nodes)} 节点 → {self._tree_f}")
        return self.root

    def _build_backbone(self):
        prev = None
        for i, ev in enumerate(self.events):
            n = self._new(kind="real", is_main=True, main_index=i, layer=1,
                          event_id=ev.get("id"), event_name=ev.get("name", ""),
                          event_date=ev.get("date", ""),
                          event_summary=ev.get("summary", "") or ev.get("significance", ""),
                          real_user=self._evidence(ev, self.user_name),
                          real_partner=self._evidence(ev, self.partner_name))
            if prev:
                prev.children.append(n)
            else:
                self.root = n
            self._main_nodes.append(n)
            prev = n

    # ── 断点续跑 ────────────────────────────────────────────
    def _try_resume(self) -> bool:
        if not self._tree_f.exists():
            return False
        try:
            data = json.loads(self._tree_f.read_text(encoding="utf-8"))
            self.root = self._node_from_dict(data)
            self.all_nodes = []
            self._collect(self.root)
            self._main_nodes = self._walk_main(self.root)
            maxn = 0
            for nd in self.all_nodes:
                m = re.match(r"wl(\d+)", nd.id)
                if m:
                    maxn = max(maxn, int(m.group(1)))
            self._n = maxn
            prog = json.loads(self._prog.read_text(encoding="utf-8")) if self._prog.exists() else {}
            self._fork_ids = prog.get("fork_ids") or [n.event_id for n in self._main_nodes if n.is_fork_point]
            self._forks_done = set(prog.get("forks_done") or
                                   [n.event_id for n in self._main_nodes if n.is_fork_point and n.children
                                    and any(c.kind == "hypo" for c in n.children)])
            print(f"  [resume] 载入 {len(self.all_nodes)} 节点，已完成 fork {sorted(self._forks_done)}")
            return True
        except Exception as e:
            print(f"  [resume] 失败，重新开始: {e}")
            self.root = None
            self.all_nodes = []
            self._main_nodes = []
            self._n = 0
            return False

    def _node_from_dict(self, d: dict) -> Node:
        kids = d.pop("children", [])
        node = Node(**{k: d.get(k) for k in Node.__dataclass_fields__ if k != "children"})
        node.children = [self._node_from_dict(c) for c in kids]
        return node

    def _collect(self, n: Node):
        self.all_nodes.append(n)
        for c in n.children:
            self._collect(c)

    def _walk_main(self, root: Node) -> list[Node]:
        chain, cur = [], root
        while cur:
            chain.append(cur)
            cur = next((c for c in cur.children if c.is_main), None)
        return chain

    def _save_progress(self, status: str, done: int):
        self._prog.write_text(json.dumps({
            "status": status, "mode": self.mode,
            "total_forks": len(self._fork_ids), "forks_done_count": done,
            "fork_ids": self._fork_ids, "forks_done": sorted(self._forks_done),
            "total_nodes": len(self.all_nodes), "main_nodes": len(self._main_nodes),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    def _save(self):
        def to_dict(n: Node) -> dict:
            d = {f: getattr(n, f) for f in Node.__dataclass_fields__ if f != "children"}
            d["children"] = [to_dict(c) for c in n.children]
            return d
        if self.root:
            self._tree_f.write_text(json.dumps(to_dict(self.root), ensure_ascii=False, indent=2),
                                    encoding="utf-8")
