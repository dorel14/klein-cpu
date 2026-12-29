#!/usr/bin/env python3
"""
MCP server for klein-cpu / FLUX.2 Klein 4B (stable-diffusion.cpp on CPU).

Transport (env):
  MCP_TRANSPORT=streamable-http (defaut) | sse | stdio
  MCP_HOST=0.0.0.0
  MCP_PORT=8002
  MCP_TOKEN=<secret>   obligatoire en http/sse (Authorization: Bearer <token>)

Endpoints streamable-http : http://host:8002/mcp
Endpoints sse (legacy)     : http://host:8002/sse  +  /messages/
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

try:
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:
    from mcp.server.fastmcp import FastMCP as _Server  # mcp 1.x

mcp = _Server(
    "klein-cpu",
    instructions=(
        "Generation d'images CPU via FLUX.2 klein 4B (stable-diffusion.cpp). "
        "Utilise generate_image avec un prompt positif detaille. "
        "Les LoRA se placent dans models/loras et s'activent avec "
        "<lora:nom:force> dans le prompt ou via le parametre loras."
    ),
)

BASE = Path(os.environ.get("BASE", Path.home() / "image-cpu")).expanduser()
MODELS = BASE / "models"
LORAS = MODELS / "loras"
OUT = BASE / "out"
BIN = Path(os.environ.get("BIN", BASE / "src" / "build" / "bin" / "sd-cli"))

FORMATS = {
    "test": (256, 256),
    "portrait": (288, 512),
    "portrait-hd": (576, 1024),
    "carre": (512, 512),
    "paysage": (512, 288),
}


def _resolve_size(fmt: str) -> tuple[int, int]:
    if fmt in FORMATS:
        return FORMATS[fmt]
    m = re.fullmatch(r"(\d+)x(\d+)", fmt.strip())
    if not m:
        raise ValueError(f"Format inconnu: {fmt!r}. Utilise test|portrait|portrait-hd|carre|paysage ou LxH")
    w, h = int(m.group(1)), int(m.group(2))
    if w % 32 or h % 32:
        raise ValueError("Largeur et hauteur doivent etre multiples de 32")
    return w, h


def _cores() -> int:
    try:
        out = subprocess.check_output(
            ["bash", "-c", "lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l"],
            text=True,
        ).strip()
        n = int(out)
        return n if n >= 1 else os.cpu_count() or 1
    except Exception:
        return os.cpu_count() or 1


def _build_prompt(prompt: str, loras: Optional[list[str]]) -> str:
    p = prompt.strip()
    if not loras:
        return p
    for item in loras:
        item = item.strip()
        if item.startswith("<lora:") and item.endswith(">"):
            tag = item
        elif ":" in item:
            name, strength = item.rsplit(":", 1)
            tag = f"<lora:{name}:{strength}>"
        else:
            tag = f"<lora:{item}:1.0>"
        if tag not in p and f"<lora:{item.split(':')[0]}" not in p:
            p = f"{p} {tag}"
    return p


@mcp.tool()
def status() -> str:
    """Etat de l'installation: binaire, modeles, LoRA, chemins."""
    lines = [
        f"BASE={BASE}",
        f"BIN={BIN} ({'OK' if BIN.is_file() else 'MANQUANT' })",
        f"DIT klein={MODELS / 'klein-q4_K.gguf'} ({'OK' if (MODELS / 'klein-q4_K.gguf').is_file() else 'manquant' })",
        f"LLM abl={MODELS / 'te4-abl.gguf'} ({'OK' if (MODELS / 'te4-abl.gguf').is_file() else 'manquant' })",
        f"TAE={MODELS / 'tae2.safetensors'} ({'OK' if (MODELS / 'tae2.safetensors').is_file() else 'manquant' })",
        f"LORAS dir={LORAS}",
        f"FA={os.environ.get('FA', '1')} TOKENS={os.environ.get('TOKENS', os.environ.get('SD_KLEIN_MIN_TOKENS', '64'))}",
    ]
    if LORAS.is_dir():
        files = sorted(p.name for p in LORAS.iterdir() if p.suffix.lower() in {".safetensors", ".ckpt"})
        lines.append(f"LoRA files: {files or '(aucun)'}")
    else:
        lines.append("LoRA dir: absent (cree au premier setup)")
    lines.append(f"OUT={OUT}")
    return "\n".join(lines)


@mcp.tool()
def list_loras() -> str:
    """Liste les LoRA disponibles dans models/loras (nom utilisable dans <lora:NOM:force>)."""
    if not LORAS.is_dir():
        return "Dossier models/loras absent. Lance setup ou cree-le."
    files = sorted(
        p.stem for p in LORAS.iterdir() if p.suffix.lower() in {".safetensors", ".ckpt"}
    )
    if not files:
        return "Aucun LoRA. Place des .safetensors dans " + str(LORAS)
    return "\n".join(files)


@mcp.tool()
def generate_image(
    prompt: str,
    negative_prompt: str = "",
    format: str = "portrait",
    seed: int = 42,
    steps: int = 3,
    threads: Optional[int] = None,
    loras: Optional[list[str]] = None,
    cfg_scale: float = 1.0,
    flash_attn: bool = True,
) -> str:
    """
    Genere une image avec FLUX.2 klein 4B (CPU).

    Args:
        prompt: prompt positif (detaille). Tu peux y mettre <lora:nom:0.8>.
        negative_prompt: ce qu'on veut eviter. Sur klein (cfg=1) l'effet est faible ;
            reformule plutot en positif si possible.
        format: test | portrait | portrait-hd | carre | paysage | ou LxH (multiples de 32).
        seed: graine RNG.
        steps: nombre d'etapes (3 par defaut pour klein).
        threads: threads CPU (defaut = cœurs physiques, pas HT).
        loras: liste optionnelle ["mon_style", "autre:0.7"] ajoutes au prompt.
        cfg_scale: 1.0 recommande pour klein distille.
        flash_attn: --diffusion-fa (moins de RAM ; recommande).
    """
    if not BIN.is_file():
        return f"Erreur: binaire introuvable ({BIN}). Lance d'abord ./image-cpu.sh setup"

    dit = MODELS / "klein-q4_K.gguf"
    llm = MODELS / "te4-abl.gguf"
    tae = MODELS / "tae2.safetensors"
    for p, label in ((dit, "DiT"), (llm, "LLM abliterated"), (tae, "TAE")):
        if not p.is_file():
            return f"Erreur: {label} manquant ({p}). Lance ./image-cpu.sh setup"

    try:
        w, h = _resolve_size(format)
    except ValueError as e:
        return f"Erreur: {e}"

    full_prompt = _build_prompt(prompt, loras)
    t = threads if threads and threads > 0 else _cores()
    OUT.mkdir(parents=True, exist_ok=True)
    LORAS.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = OUT / f"{stamp}-{w}x{h}-{seed}.png"

    cmd = [
        str(BIN),
        "--diffusion-model", str(dit),
        "--llm", str(llm),
        "--tae", str(tae),
        "-p", full_prompt,
        "--cfg-scale", str(cfg_scale),
        "--sampling-method", "euler",
        "--steps", str(steps),
        "-W", str(w),
        "-H", str(h),
        "--seed", str(seed),
        "-t", str(t),
        "--params-backend", "te=disk",
        "--lora-model-dir", str(LORAS),
        "-o", str(out_path),
    ]
    if flash_attn:
        cmd.append("--diffusion-fa")
    if negative_prompt.strip():
        cmd.extend(["-n", negative_prompt.strip()])

    env = os.environ.copy()
    env.setdefault("SD_KLEIN_MIN_TOKENS", os.environ.get("TOKENS", "64"))
    env["OMP_NUM_THREADS"] = str(t)
    env.setdefault("OMP_PROC_BIND", "close")
    env.setdefault("OMP_PLACES", "cores")

    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            timeout=int(os.environ.get("GEN_TIMEOUT", "3600")),
        )
    except subprocess.TimeoutExpired:
        return "Erreur: timeout generation"

    elapsed = time.time() - t0
    if proc.returncode != 0 or not out_path.is_file():
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        return f"Echec (code {proc.returncode}) en {elapsed:.0f}s\n{tail}"

    return (
        f"OK\n"
        f"image: {out_path}\n"
        f"size: {w}x{h}\n"
        f"seed: {seed}\n"
        f"steps: {steps}\n"
        f"threads: {t}\n"
        f"flash_attn: {flash_attn}\n"
        f"elapsed_s: {elapsed:.1f}\n"
        f"prompt: {full_prompt}\n"
        f"negative: {negative_prompt or '(vide)'}"
    )


def _run_http(transport: str) -> None:
    """HTTP streamable-http ou SSE legacy, avec Bearer MCP_TOKEN."""
    import secrets

    import uvicorn
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response

    host = os.environ.get("MCP_HOST", "0.0.0.0")
    port = int(os.environ.get("MCP_PORT", "8002"))
    expected = os.environ.get("MCP_TOKEN", "").strip()
    if not expected:
        raise SystemExit(
            "MCP_TOKEN est obligatoire en mode HTTP/SSE. "
            "Ex: export MCP_TOKEN=$(openssl rand -hex 24)"
        )

    class BearerAuthMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next):
            # health sans auth pour les probes docker/k8s
            if request.url.path in ("/health", "/healthz"):
                return JSONResponse({"status": "ok", "service": "klein-cpu"})
            auth = request.headers.get("authorization") or ""
            token = ""
            if auth.lower().startswith("bearer "):
                token = auth[7:].strip()
            elif auth.strip():
                token = auth.strip()
            if not token or not secrets.compare_digest(token, expected):
                return JSONResponse({"error": "unauthorized"}, status_code=401)
            return await call_next(request)

    if transport == "sse":
        app = mcp.sse_app()
        path_hint = f"http://{host}:{port}/sse"
    else:
        # streamable-http (recommandé ; SSE legacy = transport=sse)
        app = mcp.streamable_http_app()
        path_hint = f"http://{host}:{port}/mcp"

    app.add_middleware(BearerAuthMiddleware)

    print(f"klein-cpu MCP {transport} on {path_hint}", flush=True)
    print("Auth: Authorization: Bearer $MCP_TOKEN", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    transport = os.environ.get("MCP_TRANSPORT", "streamable-http").strip().lower()
    if transport in ("http", "streamable", "streamable-http", "streamable_http"):
        _run_http("streamable-http")
    elif transport == "sse":
        _run_http("sse")
    else:
        mcp.run(transport="stdio")
