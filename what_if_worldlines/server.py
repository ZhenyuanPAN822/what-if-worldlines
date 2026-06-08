# -*- coding: utf-8 -*-
"""FastAPI 后端 — What-If Worldlines 服务端"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from .parser import parse, get_participants
from .distiller import distill_both
from .event_extractor import extract_events
from .worldline_engine import WorldlineEngine
from .path_picker import pick_archive
from .archive_writer import rewrite_archive
from .llm import LlmCfg

app = FastAPI(title="What-If Worldlines", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

DATA_DIR = Path(__file__).resolve().parent.parent / "output"
DATA_DIR.mkdir(parents=True, exist_ok=True)
jobs: dict[str, dict] = {}

def _job_dir(job_id: str) -> Path:
    d = DATA_DIR / "_jobs" / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d

def _save_job(job_id: str):
    (_job_dir(job_id) / "meta.json").write_text(
        json.dumps(jobs[job_id], ensure_ascii=False, indent=2), encoding="utf-8")

# ─── API ────────────────────────────────────────────────────────

@app.get("/api/jobs")
async def list_jobs():
    return [{"id": jid, "status": j["status"], "created": j.get("created", "")}
            for jid, j in jobs.items()]

@app.post("/api/upload")
async def upload_chat(file: UploadFile = File(...)):
    job_id = uuid.uuid4().hex[:12]
    jd = _job_dir(job_id)
    file_path = jd / file.filename
    with open(file_path, "wb") as f:
        f.write(await file.read())
    messages = parse(file_path)
    participants = get_participants(messages)
    jobs[job_id] = {
        "id": job_id, "status": "uploaded", "file_path": str(file_path),
        "message_count": len(messages), "participants": participants,
        "created": datetime.now().isoformat(),
    }
    _save_job(job_id)
    return {"job_id": job_id, "messages": len(messages), "participants": participants[:2]}

@app.post("/api/start/{job_id}")
async def start_pipeline(job_id: str, goal: str = Form("建立恋爱关系"),
                         node_count: int = Form(10), fork_count: int = Form(5),
                         mode: str = Form("confidence"), soft_depth: int = Form(5),
                         soft_float: int = Form(3), fixed_depth: int = Form(5),
                         user_name: str = Form(""), partner_name: str = Form(""),
                         # LLM 配置（可选；空则回退到 .env）
                         api_format: str = Form("openai"),
                         api_key: str = Form(""), base_url: str = Form(""),
                         model: str = Form("")):
    if job_id not in jobs:
        # 容错：从盘里恢复
        mp = _job_dir(job_id) / "meta.json"
        if mp.exists(): jobs[job_id] = json.loads(mp.read_text(encoding="utf-8"))
        else: raise HTTPException(404, "Job not found")
    job = jobs[job_id]
    messages = parse(job["file_path"])
    participants = job["participants"]
    if not user_name: user_name = participants[0]
    if not partner_name: partner_name = participants[1] if len(participants) > 1 else "对方"
    cfg = {"node_count": node_count, "fork_count": fork_count, "mode": mode,
           "soft_depth": soft_depth, "soft_float": soft_float, "fixed_depth": fixed_depth}
    llm_cfg = LlmCfg.from_form(api_format=api_format, api_key=api_key,
                                base_url=base_url, model=model)
    job["status"] = "running"; job["user_name"] = user_name
    job["partner_name"] = partner_name; job["goal"] = goal; job["config"] = cfg
    job["llm"] = llm_cfg.to_safe_dict()  # 仅落盘脱敏字段
    _save_job(job_id)
    asyncio.create_task(_run_pipeline(job_id, messages, user_name, partner_name, goal, cfg, llm_cfg))
    return {"job_id": job_id, "status": "running", "config": cfg, "llm": llm_cfg.to_safe_dict()}

async def _run_pipeline(job_id, messages, user_name, partner_name, goal, cfg, llm_cfg: LlmCfg):
    job = jobs[job_id]; jd = _job_dir(job_id)
    try:
        job["status"] = "distilling"; _save_job(job_id)
        dr = await distill_both(messages, user_name, partner_name,
                                 output_dir=jd / "distillations", llm_cfg=llm_cfg)
        job["status"] = "extracting_events"; _save_job(job_id)
        events = await extract_events(messages, max_events=cfg["node_count"],
                                       output_dir=jd / "events", llm_cfg=llm_cfg)
        job["status"] = "simulating"; _save_job(job_id)
        engine = WorldlineEngine(
            persona_user=dr["user"]["persona"], persona_partner=dr["partner"]["persona"],
            events=events, goal=goal, user_name=user_name, partner_name=partner_name,
            fork_count=cfg["fork_count"], mode=cfg["mode"], soft_depth=cfg["soft_depth"],
            soft_float=cfg["soft_float"], fixed_depth=cfg["fixed_depth"],
            output_dir=jd / "worldlines", llm_cfg=llm_cfg)
        await engine.run()
        job["status"] = "completed"; job["total_nodes"] = len(engine.all_nodes)
        job["events_count"] = len(events)
    except Exception as e:
        job["status"] = "failed"; job["error"] = str(e)
    _save_job(job_id)

@app.get("/api/status/{job_id}")
async def job_status(job_id: str):
    if job_id not in jobs:
        mp = _job_dir(job_id) / "meta.json"
        if mp.exists(): jobs[job_id] = json.loads(mp.read_text(encoding="utf-8"))
        else: raise HTTPException(404, "Job not found")
    j = jobs[job_id]
    result = {"job_id": job_id, "status": j["status"], "message_count": j.get("message_count", 0),
              "user_name": j.get("user_name", ""), "partner_name": j.get("partner_name", ""),
              "total_nodes": j.get("total_nodes", 0), "events_count": j.get("events_count", 0),
              "error": j.get("error", "")}
    pf = _job_dir(job_id) / "worldlines" / "_progress.json"
    if pf.exists(): result["progress"] = json.loads(pf.read_text(encoding="utf-8"))
    return result

@app.get("/api/result/{job_id}")
async def get_result(job_id: str):
    tf = _job_dir(job_id) / "worldlines" / "worldline_tree.json"
    if not tf.exists(): raise HTTPException(404, "Result not ready")
    return JSONResponse(json.loads(tf.read_text(encoding="utf-8")))

# ─── 档案（step3）────────────────────────────────────────────────

def _archive_path(job_id: str) -> Path: return _job_dir(job_id) / "archive.json"
def _archive_progress_path(job_id: str) -> Path: return _job_dir(job_id) / "_archive_progress.json"

def _load_personas(jd: Path) -> tuple[dict, dict]:
    pu_p = jd / "distillations" / "user" / "persona.json"
    pp_p = jd / "distillations" / "partner" / "persona.json"
    pflat = jd / "distillations" / "persona.json"
    pu = json.loads(pu_p.read_text(encoding="utf-8")) if pu_p.exists() else (
        json.loads(pflat.read_text(encoding="utf-8")) if pflat.exists() else {})
    pp = json.loads(pp_p.read_text(encoding="utf-8")) if pp_p.exists() else pu
    return pu, pp

@app.post("/api/archive/{job_id}")
async def start_archive(job_id: str, force: bool = False,
                        api_key: str = Form(""), base_url: str = Form(""),
                        model: str = Form("")):
    if job_id not in jobs:
        # 容错：从盘里恢复
        mp = _job_dir(job_id) / "meta.json"
        if mp.exists(): jobs[job_id] = json.loads(mp.read_text(encoding="utf-8"))
        else: raise HTTPException(404, "Job not found")
    jd = _job_dir(job_id)
    tf = jd / "worldlines" / "worldline_tree.json"
    if not tf.exists(): raise HTTPException(400, "World-tree not ready, run /api/start first")
    if _archive_path(job_id).exists() and not force:
        return {"job_id": job_id, "status": "cached"}
    job = jobs[job_id]
    if job.get("archive_status") == "running":
        return {"job_id": job_id, "status": "running"}
    # 优先用本次提交的 cfg，其次回退到 job 落盘的 llm 字段（base_url/model），api_key 必从本次提交
    saved_llm = job.get("llm") or {}
    llm_cfg = LlmCfg.from_form(api_key=api_key,
                                base_url=base_url or saved_llm.get("base_url", ""),
                                model=model or saved_llm.get("model", ""))
    job["archive_status"] = "running"
    _save_job(job_id)
    asyncio.create_task(_run_archive(job_id, llm_cfg))
    return {"job_id": job_id, "status": "running"}

async def _run_archive(job_id: str, llm_cfg: LlmCfg):
    job = jobs[job_id]; jd = _job_dir(job_id)
    try:
        tree = json.loads((jd / "worldlines" / "worldline_tree.json").read_text(encoding="utf-8"))
        pu, pp = _load_personas(jd)
        archive = pick_archive(tree, k_per_side=9)
        def progress_cb(p): _archive_progress_path(job_id).write_text(
            json.dumps(p, ensure_ascii=False), encoding="utf-8")
        progress_cb({"phase": "writing", "done": 0,
                     "total": len(archive["success"]) + len(archive["fail"])})
        archive = await rewrite_archive(
            archive, pu, pp,
            user_name=job.get("user_name", ""), partner_name=job.get("partner_name", ""),
            goal=job.get("goal", "建立恋爱关系"), progress_cb=progress_cb,
            llm_cfg=llm_cfg,
        )
        _archive_path(job_id).write_text(
            json.dumps(archive, ensure_ascii=False, indent=2), encoding="utf-8")
        job["archive_status"] = "completed"
        progress_cb({"phase": "done",
                     "done": len(archive["success"]) + len(archive["fail"]),
                     "total": len(archive["success"]) + len(archive["fail"])})
    except Exception as e:
        job["archive_status"] = "failed"; job["archive_error"] = str(e)
        _archive_progress_path(job_id).write_text(
            json.dumps({"phase": "failed", "error": str(e)}, ensure_ascii=False), encoding="utf-8")
    _save_job(job_id)

@app.get("/api/archive/{job_id}")
async def get_archive(job_id: str):
    p = _archive_path(job_id)
    if not p.exists(): raise HTTPException(404, "Archive not ready")
    return JSONResponse(json.loads(p.read_text(encoding="utf-8")))

@app.get("/api/archive/{job_id}/status")
async def archive_status(job_id: str):
    job = jobs.get(job_id, {})
    status = job.get("archive_status", "idle")
    prog_file = _archive_progress_path(job_id)
    prog = json.loads(prog_file.read_text(encoding="utf-8")) if prog_file.exists() else {}
    return {"job_id": job_id, "status": status, "progress": prog,
            "ready": _archive_path(job_id).exists()}

# ─── 前端 ──────────────────────────────────────────────────────

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
FRONTEND_DIR.mkdir(exist_ok=True)

HTML_CONTENT = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>What-If Worldlines</title>
<script src="https://d3js.org/d3.v7.min.js"></script>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:system-ui,sans-serif;background:#0a0a0f;color:#e0e0e0}
header{background:#12121a;padding:12px 24px;border-bottom:1px solid #1e1e2e;display:flex;justify-content:space-between;align-items:center}
h1{font-size:18px;font-weight:600}
main{display:flex;height:calc(100vh - 49px)}
#sidebar{width:320px;background:#0d0d14;border-right:1px solid #1e1e2e;overflow-y:auto;padding:16px;flex-shrink:0}
#sidebar h2{font-size:14px;color:#a0a0c0;margin-bottom:12px}
#chart{flex:1;overflow:auto;position:relative}
.card{background:#12121a;border:1px solid #1e1e2e;border-radius:6px;padding:12px;margin-bottom:12px}
.card label{display:block;font-size:12px;color:#888;margin-bottom:4px}
input,button{padding:6px 10px;border-radius:4px;border:1px solid #2a2a3a;background:#1a1a24;color:#e0e0e0;font-size:13px;width:100%;margin-bottom:8px}
button{background:#7c3aed;border-color:#7c3aed;cursor:pointer;font-weight:500;margin-top:4px}
button:hover{background:#6d28d9}
button:disabled{opacity:0.5}
#status{font-size:12px;padding:6px 8px;border-radius:4px;margin-top:4px}
.status-running{background:#1a1a30;color:#a78bfa}
.status-completed{background:#0a1a0a;color:#4ade80}
#node-detail{position:fixed;right:16px;top:60px;width:280px;background:#12121a;border:1px solid #2a2a3a;border-radius:8px;padding:14px;display:none;z-index:10;font-size:12px;line-height:1.5}
#node-detail h3{font-size:14px;margin-bottom:8px}
</style>
</head>
<body>
<header>
  <h1>What-If Worldlines</h1>
  <span style="font-size:12px;color:#666">世界线分支模拟器</span>
</header>
<main>
<div id="sidebar">
  <div class="card">
    <h2>1. 上传聊天记录</h2>
    <input type="file" id="fileInput" accept=".csv,.json,.txt">
    <button onclick="upload()">上传解析</button>
    <div id="uploadResult" style="font-size:11px;color:#666;margin-top:4px"></div>
  </div>
  <div class="card">
    <h2>2. 配置模拟</h2>
    <label>终极目标</label>
    <input id="goalInput" value="建立恋爱关系">
    <label>主人公（可选）</label>
    <input id="userName" placeholder="自动检测">
    <label>对方（可选）</label>
    <input id="partnerName" placeholder="自动检测">
    <button onclick="start()" id="startBtn" disabled>开始模拟</button>
    <div id="status"></div>
  </div>
  <div class="card" style="font-size:11px;color:#666">
    <b>图例：</b><br>
    <span style="color:#4ade80">●</span> 进行中 &nbsp;
    <span style="color:#f87171">●</span> 已终止<br>
    节点越大 = 深度越深<br>
    悬停查看详情
  </div>
</div>
<div id="chart"></div>
</main>
<div id="node-detail"></div>

<script>
let jobId = localStorage.getItem('wiw_jobId') || null;
let pollTimer = null;

if (jobId) {
  document.getElementById('uploadResult').innerText = '已加载任务: ' + jobId;
  document.getElementById('startBtn').disabled = false;
  poll();
}

async function upload() {
  const file = document.getElementById('fileInput').files[0];
  if (!file) return alert('请选择文件');
  const fd = new FormData(); fd.append('file', file);
  const r = await fetch('/api/upload', {method:'POST', body:fd});
  const data = await r.json();
  jobId = data.job_id;
  localStorage.setItem('wiw_jobId', jobId);
  document.getElementById('uploadResult').innerText =
    data.messages + ' 条消息, ' + data.participants.join(' vs ');
  document.getElementById('startBtn').disabled = false;
}

async function start() {
  if (!jobId) return;
  document.getElementById('startBtn').disabled = true;
  const fd = new FormData();
  fd.append('goal', document.getElementById('goalInput').value);
  fd.append('user_name', document.getElementById('userName').value);
  fd.append('partner_name', document.getElementById('partnerName').value);
  await fetch('/api/start/' + jobId, {method:'POST', body:fd});
  updateStatus({status:'running'});
  pollTimer = setInterval(poll, 5000);
}

async function poll() {
  if (!jobId) return;
  const r = await fetch('/api/status/' + jobId);
  const s = await r.json();
  updateStatus(s);
  if (s.status === 'completed' || s.status === 'failed') {
    if (pollTimer) clearInterval(pollTimer);
    if (s.status === 'completed') loadResult();
  }
}

function updateStatus(s) {
  const el = document.getElementById('status');
  el.className = 'status-' + (s.status || 'running');
  let txt = (s.status || 'running');
  if (s.progress) {
    txt += ' E' + s.progress.event_index + '/' + s.progress.total_events;
    txt += ' | ' + s.progress.active_branches + ' branches';
  }
  if (s.error) txt += ' ERR: ' + s.error;
  el.innerText = txt;
}

async function loadResult() {
  const r = await fetch('/api/result/' + jobId);
  const tree = await r.json();
  drawTree(tree);
}

function drawTree(data) {
  const chart = document.getElementById('chart');
  chart.innerHTML = '';
  const w = chart.clientWidth, h = chart.clientHeight;
  if (w < 100) return;

  const root = d3.hierarchy(data, d => d.children || []);
  const treeLayout = d3.tree().nodeSize([30, Math.max(80, w / (root.height + 1))]);
  treeLayout(root);

  let x0 = Infinity, x1 = -x0;
  root.each(d => { if (d.x > x1) x1 = d.x; if (d.x < x0) x0 = d.x; });

  const svg = d3.select('#chart').append('svg')
    .attr('width', w).attr('height', h)
    .attr('viewBox', [0, 0, w, h]);

  const g = svg.append('g').attr('transform', `translate(60,${(h - (x1 - x0)) / 2 - x0})`);

  g.append('g').attr('fill','none').attr('stroke','#2a2a3a').attr('stroke-width',1.5)
    .selectAll('path').data(root.links()).join('path')
    .attr('d', d3.linkHorizontal().x(d => d.y).y(d => d.x));

  const node = g.append('g').selectAll('g').data(root.descendants()).join('g')
    .attr('transform', d => `translate(${d.y},${d.x})`);

  node.append('circle')
    .attr('r', d => 4 + d.depth * 1.2)
    .attr('fill', d => d.data.should_terminate ? '#f87171' : '#4ade80')
    .attr('stroke', '#12121a').attr('stroke-width', 1)
    .on('mouseenter', function(ev, d) {
      const dd = document.getElementById('node-detail');
      dd.innerHTML = `<h3 style="color:${d.data.should_terminate?'#f87171':'#4ade80'}">${d.data.event_name||'根'}${d.data.option_chosen?' ['+d.data.option_chosen+']':''}</h3>
        <span style="color:#888">无法达成置信度: ${d.data.confidence_cannot_achieve}%</span>
        ${d.data.user_text?'<br><b>'+d.data.speaker+':</b> '+d.data.user_text.substring(0,80):''}
        ${d.data.partner_response?'<br><b>'+d.data.partner+':</b> '+d.data.partner_response.substring(0,80):''}
        ${d.data.ending_name?'<br><b>结局:</b> '+d.data.ending_name:''}
        <br><span style="color:#555">${(d.data.confidence_reasoning||'').substring(0,80)}</span>`;
      dd.style.display = 'block';
    })
    .on('mouseleave', () => { document.getElementById('node-detail').style.display = 'none'; });

  node.append('text').attr('dy','-0.6em').attr('x',10).attr('text-anchor','start')
    .attr('fill','#a0a0c0').attr('font-size','10px')
    .text(d => { let l = d.data.event_name||''; if(d.data.option_chosen) l+=' ['+d.data.option_chosen+']'; return l.length>14?l.substring(0,13)+'…':l; });

  node.append('text').attr('dy','0.9em').attr('x',10).attr('text-anchor','start')
    .attr('fill','#666').attr('font-size','9px')
    .text(d => d.data.confidence_cannot_achieve ? d.data.confidence_cannot_achieve+'%' : '');
}
</script>
</body>
</html>"""

(FRONTEND_DIR / "index.html").write_text(HTML_CONTENT, encoding="utf-8")

@app.get("/")
async def serve_frontend():
    # 端到端前端（神圣时间线 + 上传/配置/进度），位于 wiw 根目录
    return FileResponse(str(Path(__file__).resolve().parent.parent / "webapp.html"))

@app.get("/worldtree")
async def serve_worldtree():
    return FileResponse(str(FRONTEND_DIR / "worldtree.html"))

@app.get("/archive")
async def serve_archive():
    return FileResponse(str(FRONTEND_DIR / "archive.html"))

def main():
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=7001)

if __name__ == "__main__":
    main()
