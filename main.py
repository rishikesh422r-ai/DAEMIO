"""
DAEMIO — AI Workspace Backend
FastAPI + OpenAI-compatible model API + SQLite/local workspace.

Safety design:
- The model can only use the explicit workspace tools below.
- File operations are restricted to DAEMIO_WORKSPACE.
- No shell, arbitrary Python execution, or unrestricted network tool is exposed.
- Deployment is a separate endpoint and requires explicit user approval.
- Set authentication (for example, DAEMIO_AUTH_TOKEN) before exposing this API publicly.
"""

from __future__ import annotations

from dotenv import load_dotenv

# Load .env before reading any environment variables.
load_dotenv()

import ast
import asyncio
import subprocess
import json
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

APP_NAME = "DAEMIO"
APP_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(
    os.getenv("DAEMIO_WORKSPACE", str(BASE_DIR / "daemio_workspace"))
).resolve()
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

IS_VERCEL = bool(os.getenv("VERCEL"))
DB_PATH = Path(
    os.getenv(
        "DAEMIO_DB_PATH",
        "/tmp/daemio.db" if IS_VERCEL else str(BASE_DIR / "daemio.db"),
    )
)
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

API_KEY = os.getenv("AICREDITS_API_KEY", "").strip()
API_BASE_URL = os.getenv(
    "DAEMIO_BASE_URL", "https://api.aicredits.in/v1"
).rstrip("/")
MODEL_NAME = os.getenv("DAEMIO_MODEL", "openai/gpt-oss-120b")
MODEL_TIMEOUT = float(os.getenv("DAEMIO_MODEL_TIMEOUT", "180"))
MAX_AGENT_ITERATIONS = max(
    1, min(int(os.getenv("MAX_AGENT_ITERATIONS", "10")), 15)
)

MAX_FILE_SIZE = 20_000
MAX_TOTAL_WORKSPACE_FILES = 10
MAX_CHAT_CHARS = 20_000
MAX_HISTORY_MESSAGES = 30
MAX_OUTPUT_CHARS = 24_000

AUTH_TOKEN = os.getenv("DAEMIO_AUTH_TOKEN", "").strip()
ALLOWED_ORIGINS = [
    item.strip()
    for item in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,"
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if item.strip()
]

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("daemio")

app = FastAPI(title="DAEMIO AI Workspace API", version=APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

# ---------------------------------------------------------------------------
# Database and temporary Vercel memory
# ---------------------------------------------------------------------------

VERCEL_MEMORY: dict[str, list[dict[str, Any]]] = {}


def db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=20)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with db_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                project_id TEXT,
                messages_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS projects (
                project_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


init_db()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def check_auth(authorization: str | None) -> None:
    if not AUTH_TOKEN:
        return
    expected = f"Bearer {AUTH_TOKEN}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="Authentication required.")


def load_history(conversation_id: str) -> list[dict[str, Any]]:
    if IS_VERCEL:
        return VERCEL_MEMORY.get(conversation_id, [])[-MAX_HISTORY_MESSAGES:]

    with db_connection() as conn:
        row = conn.execute(
            "SELECT messages_json FROM conversations WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()

    if not row:
        return []

    try:
        data = json.loads(row["messages_json"])
        return data[-MAX_HISTORY_MESSAGES:] if isinstance(data, list) else []
    except (TypeError, json.JSONDecodeError):
        return []


def save_history(
    conversation_id: str,
    project_id: str | None,
    messages: list[dict[str, Any]],
) -> None:
    messages = messages[-MAX_HISTORY_MESSAGES:]

    if IS_VERCEL:
        VERCEL_MEMORY[conversation_id] = messages
        return

    with db_connection() as conn:
        conn.execute(
            """
            INSERT INTO conversations
                (conversation_id, project_id, messages_json, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(conversation_id) DO UPDATE SET
                project_id = excluded.project_id,
                messages_json = excluded.messages_json,
                updated_at = excluded.updated_at
            """,
            (conversation_id, project_id, json.dumps(messages), now_iso()),
        )
        conn.commit()


def save_project(project_id: str, title: str) -> None:
    stamp = now_iso()
    with db_connection() as conn:
        conn.execute(
            """
            INSERT INTO projects (project_id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(project_id) DO UPDATE SET
                title = excluded.title,
                updated_at = excluded.updated_at
            """,
            (project_id, title[:160], stamp, stamp),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Request and response models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_CHAT_CHARS)
    conversation_id: str | None = Field(default=None, max_length=128)
    project_id: str | None = Field(default=None, max_length=128)
    mode: Literal["chat", "plan", "research", "build", "solve"] = "chat"
    personality: str = Field(default="professional", max_length=40)


class DeployRequest(BaseModel):
    approved: bool = False
    provider: Literal["netlify"] = "netlify"
    site_id: str | None = Field(default=None, max_length=200)


class VerifyRequest(BaseModel):
    filename: str | None = None


# ---------------------------------------------------------------------------
# Workspace security and file helpers
# ---------------------------------------------------------------------------

ALLOWED_EXTENSIONS = {
    ".html", ".htm", ".css", ".js", ".mjs", ".json", ".txt", ".md",
    ".py", ".ts", ".tsx", ".jsx", ".yml", ".yaml", ".toml", ".svg",
}


def safe_workspace_path(filename: str) -> Path:
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("A filename is required.")

    raw = filename.replace("\\", "/").strip()
    candidate = Path(raw)

    if candidate.is_absolute() or re.match(r"^[A-Za-z]:", raw):
        raise ValueError("Absolute paths are not allowed.")

    if any(part in {"..", ""} for part in raw.split("/")):
        raise ValueError("Path traversal is not allowed.")

    resolved = (WORKSPACE_DIR / candidate).resolve()
    if resolved != WORKSPACE_DIR and WORKSPACE_DIR not in resolved.parents:
        raise ValueError("Path is outside the DAEMIO workspace.")

    return resolved


def check_extension(path: Path) -> None:
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(f"File type '{path.suffix}' is not allowed.")


def workspace_file_count() -> int:
    return sum(1 for path in WORKSPACE_DIR.rglob("*") if path.is_file())


def list_workspace_files() -> list[dict[str, Any]]:
    results = []

    for path in sorted(WORKSPACE_DIR.rglob("*")):
        if not path.is_file():
            continue

        try:
            stat = path.stat()
            results.append(
                {
                    "name": path.relative_to(WORKSPACE_DIR).as_posix(),
                    "size": stat.st_size,
                    "modified_at": datetime.fromtimestamp(
                        stat.st_mtime, timezone.utc
                    ).isoformat(),
                }
            )
        except OSError:
            continue

    return results


def write_workspace_file(filename: str, content: str) -> dict[str, Any]:
    path = safe_workspace_path(filename)
    check_extension(path)

    if len(content.encode("utf-8")) > MAX_FILE_SIZE:
        raise ValueError(f"File exceeds the {MAX_FILE_SIZE}-byte limit.")

    is_new = not path.exists()
    if is_new and workspace_file_count() >= MAX_TOTAL_WORKSPACE_FILES:
        raise ValueError("Workspace file limit reached.")

    path.parent.mkdir(parents=True, exist_ok=True)

    # Atomic replacement prevents partially written files.
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(path.parent),
            delete=False,
        ) as temp_file:
            temp_file.write(content)
            temp_path = Path(temp_file.name)

        temp_path.replace(path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)

    return {
        "status": "created" if is_new else "updated",
        "filename": path.relative_to(WORKSPACE_DIR).as_posix(),
        "bytes": path.stat().st_size,
    }


def read_workspace_file(filename: str) -> dict[str, Any]:
    path = safe_workspace_path(filename)

    if not path.is_file():
        raise ValueError("File not found.")

    if path.stat().st_size > MAX_FILE_SIZE:
        raise ValueError("File is too large to read through the agent.")

    return {
        "filename": path.relative_to(WORKSPACE_DIR).as_posix(),
        "content": path.read_text(encoding="utf-8", errors="replace"),
    }


def delete_workspace_file(filename: str) -> dict[str, Any]:
    path = safe_workspace_path(filename)

    if not path.is_file():
        raise ValueError("File not found.")

    path.unlink()
    return {
        "status": "deleted",
        "filename": path.relative_to(WORKSPACE_DIR).as_posix(),
    }


# ---------------------------------------------------------------------------
# Personalities and engine catalogue
# ---------------------------------------------------------------------------

PERSONALITIES = {
    "professional": "Clear, professional, practical, and concise.",
    "strategist": "Think strategically, identify trade-offs, and organize execution.",
    "developer": "Act as a careful software engineer. Explain implementation decisions.",
    "researcher": "Separate verified facts, assumptions, and open questions.",
    "teacher": "Teach step by step with beginner-friendly explanations.",
    "creative": "Generate original concepts while keeping them practical and buildable.",
}

ENGINES = [
    {
        "id": "agent-production",
        "name": "Agent Production Engine",
        "purpose": "Design specialist agents and coordinate their responsibilities.",
    },
    {
        "id": "innovation",
        "name": "Innovation Engine",
        "purpose": "Turn real-world problems into structured solution concepts.",
    },
    {
        "id": "creation",
        "name": "Creation Engine",
        "purpose": "Build apps, websites, prototypes, and project files.",
    },
    {
        "id": "research",
        "name": "Research Engine",
        "purpose": "Organize evidence, compare options, and summarize findings.",
    },
    {
        "id": "execution",
        "name": "Execution Engine",
        "purpose": "Coordinate approved multi-step workflows.",
    },
    {
        "id": "knowledge",
        "name": "Knowledge Engine",
        "purpose": "Maintain project context and reusable knowledge.",
    },
    {
        "id": "collaboration",
        "name": "Collaboration Engine",
        "purpose": "Prepare tasks, assignments, and review workflows for people and AI.",
    },
    {
        "id": "governance",
        "name": "Governance Engine",
        "purpose": "Apply permissions, approval gates, and audit-friendly safeguards.",
    },
]


def system_prompt(mode: str, personality: str, project_id: str | None) -> str:
    style = PERSONALITIES.get(personality, PERSONALITIES["professional"])

    return f"""
You are DAEMIO, the AI workspace agent inside DAEMIOWALL.
Your job is to help people plan, research, create, inspect, and improve real projects.
You are an agentic workspace assistant, not merely a conversational chatbot.

Operating mode: {mode}
Personality: {style}
Project ID: {project_id or "not specified"}

Core principles:
1. Understand the goal, make a short plan when work has multiple steps, then use tools.
2. Use workspace tools for file creation, updates, reading, and listing.
3. Do not claim a file was created, tested, or deployed unless a tool confirms it.
4. Never invent research evidence, credentials, test results, or deployment URLs.
5. Never request or print API keys, passwords, or private credentials.
6. Do not run shell commands, arbitrary Python, or code from user files.
7. Deployment is not available as a model tool. The user must separately call the
   deployment endpoint with approved=true. Never imply deployment happened from chat.
8. Keep file names relative to the workspace. Use complete file contents when writing.
9. If the user asks for a website, produce a coherent set of files (for example
   index.html, styles.css, app.js) and explain how to run it.
10. If requirements are unclear, make safe, reversible assumptions and state them.
11. Use the exact product spelling DAEMIO and company spelling DAEMIOWALL.
12. The platform core is named DAEMIO CORE.
"""


# ---------------------------------------------------------------------------
# Model tool definitions
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files currently inside the DAEMIO workspace.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the DAEMIO workspace.",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string"}},
                "required": ["filename"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or update a text/code file in the DAEMIO workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["filename", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": (
                "Delete a file from the DAEMIO workspace when the user "
                "explicitly requests deletion."
            ),
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string"}},
                "required": ["filename"],
                "additionalProperties": False,
            },
        },
    },
]


def execute_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    try:
        if name == "list_files":
            return {"files": list_workspace_files()}

        if name == "read_file":
            return read_workspace_file(str(arguments.get("filename", "")))

        if name == "write_file":
            return write_workspace_file(
                str(arguments.get("filename", "")),
                str(arguments.get("content", "")),
            )

        if name == "delete_file":
            return delete_workspace_file(str(arguments.get("filename", "")))

        return {"error": "Unknown tool."}

    except (ValueError, OSError) as exc:
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
# Model API and agent loop
# ---------------------------------------------------------------------------

async def model_chat(
    messages: list[dict[str, Any]],
    use_tools: bool = True,
) -> dict[str, Any]:
    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model API is not configured. "
                "Set AICREDITS_API_KEY in the server environment."
            ),
        )

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    payload: dict[str, Any] = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": 0.35,
    }

    if use_tools:
        payload["tools"] = TOOLS
        payload["tool_choice"] = "auto"

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(MODEL_TIMEOUT)
        ) as client:
            response = await client.post(
                f"{API_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            return response.json()

    except httpx.TimeoutException as exc:
        logger.warning("Model request timed out")
        raise HTTPException(
            status_code=504,
            detail="The model request timed out. Please retry.",
        ) from exc

    except httpx.HTTPStatusError as exc:
        logger.error(
            "Model API returned %s: %s",
            exc.response.status_code,
            exc.response.text[:1200],
        )
        raise HTTPException(
            status_code=502,
            detail=(
                f"Model provider error ({exc.response.status_code}). "
                "Check the model name and API account."
            ),
        ) from exc

    except httpx.HTTPError as exc:
        logger.exception("Model connection failed")
        raise HTTPException(
            status_code=502,
            detail="Could not connect to the model provider.",
        ) from exc

    except ValueError as exc:
        logger.exception("Model provider returned invalid JSON")
        raise HTTPException(
            status_code=502,
            detail="The model provider returned an invalid response.",
        ) from exc


def parse_tool_arguments(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


async def run_agent(
    user_message: str,
    history: list[dict[str, Any]],
    mode: str,
    personality: str,
    project_id: str | None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": system_prompt(mode, personality, project_id),
        }
    ]
    messages.extend(history[-MAX_HISTORY_MESSAGES:])
    messages.append({"role": "user", "content": user_message})

    actions: list[dict[str, Any]] = []
    final_text = ""

    for _iteration in range(MAX_AGENT_ITERATIONS):
        result = await model_chat(messages, use_tools=True)
        choices = result.get("choices") or []

        if not choices:
            raise HTTPException(
                status_code=502,
                detail="Model returned an empty response.",
            )

        assistant_message = choices[0].get("message") or {}
        messages.append(assistant_message)

        tool_calls = assistant_message.get("tool_calls") or []
        if not tool_calls:
            final_text = str(assistant_message.get("content") or "").strip()
            break

        for call in tool_calls:
            function = call.get("function") or {}
            tool_name = function.get("name", "")
            args = parse_tool_arguments(function.get("arguments", "{}"))
            tool_result = execute_tool(tool_name, args)

            actions.append(
                {
                    "tool": tool_name,
                    "arguments": {
                        key: (
                            "[content omitted]"
                            if key == "content"
                            else value
                        )
                        for key, value in args.items()
                    },
                    "result": tool_result,
                }
            )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "content": json.dumps(
                        tool_result,
                        ensure_ascii=False,
                    ),
                }
            )
    else:
        final_text = (
            "I reached the configured agent-iteration limit before finishing. "
            "The confirmed tool actions are listed below. You can ask me to continue."
        )

    if not final_text:
        final_text = (
            "The requested operation finished. "
            "Review the confirmed workspace actions below."
        )

    return final_text[:MAX_OUTPUT_CHARS], messages, actions


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_one_file(filename: str) -> dict[str, Any]:
    try:
        path = safe_workspace_path(filename)
    except ValueError as exc:
        return {
            "filename": filename,
            "ok": False,
            "error": str(exc),
        }

    if not path.is_file():
        return {
            "filename": filename,
            "ok": False,
            "error": "File not found.",
        }

    suffix = path.suffix.lower()

    try:
        content = path.read_text(encoding="utf-8", errors="strict")

        if suffix == ".json":
            json.loads(content)
            return {
                "filename": filename,
                "ok": True,
                "check": "valid JSON",
            }

        if suffix == ".py":
            ast.parse(content)
            return {
                "filename": filename,
                "ok": True,
                "check": "Python syntax parsed",
            }

        if suffix in {".js", ".mjs"}:
            return {
                "filename": filename,
                "ok": True,
                "check": (
                    "readable JavaScript; "
                    "runtime not executed"
                ),
            }

        if suffix in {".html", ".htm"}:
            has_html = bool(re.search(r"<html[\s>]", content, re.I))
            return {
                "filename": filename,
                "ok": has_html,
                "check": (
                    "HTML root tag found"
                    if has_html
                    else "HTML root tag not found"
                ),
            }

        return {
            "filename": filename,
            "ok": True,
            "check": "readable UTF-8 text",
        }

    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
        SyntaxError,
    ) as exc:
        return {
            "filename": filename,
            "ok": False,
            "error": str(exc),
        }


def verify_workspace(filename: str | None = None) -> dict[str, Any]:
    if filename:
        results = [verify_one_file(filename)]
    else:
        results = [
            verify_one_file(item["name"])
            for item in list_workspace_files()
        ]

    return {
        "ok": all(item["ok"] for item in results),
        "checked": len(results),
        "results": results,
    }


# ---------------------------------------------------------------------------
# Deployment — separate, explicit approval gate
# ---------------------------------------------------------------------------

def create_workspace_zip() -> Path:
    temp_dir = Path(tempfile.mkdtemp(prefix="daemio-deploy-"))
    archive = temp_dir / "site.zip"

    with zipfile.ZipFile(
        archive,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as zip_file:
        for path in WORKSPACE_DIR.rglob("*"):
            if not path.is_file():
                continue

            relative_parts = path.relative_to(WORKSPACE_DIR).parts

            if any(
                part in {
                    ".git",
                    "__pycache__",
                    ".venv",
                    "venv",
                    "node_modules",
                }
                for part in relative_parts
            ):
                continue

            if path.name.lower() in {
                ".env",
                ".env.local",
                ".env.production",
                "credentials.json",
            }:
                continue

            zip_file.write(
                path,
                path.relative_to(WORKSPACE_DIR).as_posix(),
            )

    return archive


async def deploy_to_netlify(site_id: str | None) -> dict[str, Any]:
    token = os.getenv("NETLIFY_AUTH_TOKEN", "").strip()
    target_site = (
        site_id or os.getenv("NETLIFY_SITE_ID", "")
    ).strip()

    if not token or not target_site:
        raise HTTPException(
            status_code=503,
            detail=(
                "Netlify deployment is not configured. "
                "Set NETLIFY_AUTH_TOKEN and NETLIFY_SITE_ID."
            ),
        )

    archive = create_workspace_zip()

    try:
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/zip",
            "Accept": "application/json",
        }

        archive_bytes = archive.read_bytes()

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(MODEL_TIMEOUT)
        ) as client:
            response = await client.post(
                (
                    "https://api.netlify.com/api/v1/sites/"
                    f"{target_site}/deploys"
                ),
                headers=headers,
                content=archive_bytes,
            )
            response.raise_for_status()
            data = response.json()

            return {
                "status": data.get("state", "submitted"),
                "deploy_id": data.get("id"),
                "url": data.get("ssl_url") or data.get("url"),
                "admin_url": data.get("admin_url"),
            }

    except httpx.HTTPStatusError as exc:
        logger.error(
            "Netlify deployment failed: %s",
            exc.response.text[:1000],
        )
        raise HTTPException(
            status_code=502,
            detail="Netlify rejected the deployment request.",
        ) from exc

    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail="Could not connect to Netlify.",
        ) from exc

    finally:
        shutil.rmtree(archive.parent, ignore_errors=True)


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    return {
        "company": "DAEMIOWALL",
        "platform": APP_NAME,
        "core": "DAEMIO CORE",
        "message": "DAEMIO AI Workspace API is running.",
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "daemio-api",
        "version": APP_VERSION,
    }


@app.get("/status")
async def status(
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)

    return {
        "status": "online",
        "platform": "DAEMIO",
        "company": "DAEMIOWALL",
        "core": "DAEMIO CORE",
        "model_configured": bool(API_KEY),
        "model": MODEL_NAME if API_KEY else None,
        "memory_mode": (
            "temporary in-memory (serverless)"
            if IS_VERCEL
            else "SQLite persistent local"
        ),
        "workspace": str(WORKSPACE_DIR),
        "workspace_file_count": workspace_file_count(),
        "max_agent_iterations": MAX_AGENT_ITERATIONS,
        "deployment_requires_approval": True,
        "netlify_configured": bool(
            os.getenv("NETLIFY_AUTH_TOKEN")
            and os.getenv("NETLIFY_SITE_ID")
        ),
    }


@app.get("/personalities")
async def personalities(
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)
    return {"personalities": PERSONALITIES}


@app.get("/engines")
async def engines(
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)
    return {
        "platform": "DAEMIO",
        "core": "DAEMIO CORE",
        "engines": ENGINES,
    }


@app.get("/api/capabilities")
async def capabilities(
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)

    return {
        "platform": "DAEMIO",
        "company": "DAEMIOWALL",
        "core": "DAEMIO CORE",
        "engines": ENGINES,
        "features": [
            "multi-step agent orchestration",
            "project-aware conversations",
            "six assistant personalities",
            "workspace file create, update, read, list, and delete",
            "basic file verification",
            "explicitly approved Netlify deployment",
            "local SQLite conversation history",
        ],
    }


@app.post("/chat")
async def chat(
    req: ChatRequest,
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)

    conversation_id = req.conversation_id or str(uuid.uuid4())
    project_id = req.project_id

    if project_id:
        save_project(
            project_id,
            f"DAEMIO project {project_id}",
        )

    history = load_history(conversation_id)

    answer, _full_messages, actions = await run_agent(
        user_message=req.message,
        history=history,
        mode=req.mode,
        personality=req.personality,
        project_id=project_id,
    )

    # Store only user/assistant conversational turns.
    # Do not store system prompts or tool payloads in conversation history.
    updated_history = history + [
        {"role": "user", "content": req.message},
        {"role": "assistant", "content": answer},
    ]

    save_history(
        conversation_id,
        project_id,
        updated_history,
    )

    return {
        "status": "success",
        "platform": "DAEMIO",
        "conversation_id": conversation_id,
        "project_id": project_id,
        "mode": req.mode,
        "response": answer,
        "actions": actions,
        "iterations_limit": MAX_AGENT_ITERATIONS,
        "deployment_performed": False,
    }


@app.get("/workspace/files")
async def workspace_files(
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)

    return {
        "workspace": "DAEMIO",
        "files": list_workspace_files(),
    }


@app.post("/workspace/verify")
async def workspace_verify(
    req: VerifyRequest,
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)
    return verify_workspace(req.filename)


@app.post("/workspace/deploy")
async def workspace_deploy(
    req: DeployRequest,
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)

    if not req.approved:
        raise HTTPException(
            status_code=403,
            detail=(
                "Deployment blocked. Review the workspace and submit "
                "approved=true to confirm deployment."
            ),
        )

    verification = verify_workspace()

    if not verification["ok"]:
        raise HTTPException(
            status_code=400,
            detail={
                "message": (
                    "Workspace verification failed; "
                    "deployment was not started."
                ),
                "verification": verification,
            },
        )

    result = await deploy_to_netlify(req.site_id)

    return {
        "status": "deployment_submitted",
        "provider": "netlify",
        "approval_received": True,
        "deployment": result,
    }


@app.get("/workspace/health")
async def workspace_health(
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)

    return {
        "ok": True,
        "workspace_exists": WORKSPACE_DIR.exists(),
        "files": workspace_file_count(),
        "verification": verify_workspace(),
    }




# ===========================================================================
# DAEMIO MULTI-AGENT ORCHESTRATION LAYER
# ===========================================================================

SPECIALIST_AGENTS = {
    "innovation": {
        "name": "Innovation Specialist",
        "mission": "Analyze the problem, identify opportunities, and define a practical solution.",
        "personality": "strategist",
    },
    "research": {
        "name": "Research Specialist",
        "mission": "Structure research questions, identify evidence needs, and distinguish facts from assumptions. Do not invent web research.",
        "personality": "researcher",
    },
    "creation": {
        "name": "Creation Specialist",
        "mission": "Create and improve project files in the approved DAEMIO workspace.",
        "personality": "developer",
    },
    "execution": {
        "name": "Execution Specialist",
        "mission": "Carry out assigned workspace tasks, inspect outcomes, and report blockers.",
        "personality": "developer",
    },
    "knowledge": {
        "name": "Knowledge Specialist",
        "mission": "Summarize project decisions, requirements, constraints, and reusable context.",
        "personality": "professional",
    },
    "collaboration": {
        "name": "Collaboration Specialist",
        "mission": "Break work into clear human and AI responsibilities and identify approval needs.",
        "personality": "strategist",
    },
    "agent-production": {
        "name": "Agent Production Specialist",
        "mission": "Design specialist-agent responsibilities, interfaces, and coordination contracts.",
        "personality": "strategist",
    },
    "governance": {
        "name": "Governance Specialist",
        "mission": "Review permissions, risks, validation requirements, and approval boundaries.",
        "personality": "researcher",
    },
}

AGENT_ID_LIST = list(SPECIALIST_AGENTS.keys())
MAX_PROJECT_TASKS = 12
MAX_TASK_RETRIES = 2
BUILD_TIMEOUT_SECONDS = max(
    30, min(int(os.getenv("DAEMIO_BUILD_TIMEOUT", "300")), 900)
)


class ProjectExecuteRequest(BaseModel):
    goal: str = Field(min_length=5, max_length=MAX_CHAT_CHARS)
    project_id: str | None = Field(default=None, max_length=128)
    conversation_id: str | None = Field(default=None, max_length=128)
    max_tasks: int = Field(default=8, ge=1, le=MAX_PROJECT_TASKS)


class BuildTestRequest(BaseModel):
    operation: Literal["python_compile", "pytest", "npm_build", "npm_test"]
    approved: bool = False
    timeout_seconds: int = Field(default=180, ge=10, le=900)


class TaskStatusRequest(BaseModel):
    project_id: str = Field(min_length=1, max_length=128)


def init_orchestration_db() -> None:
    with db_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_runs (
                run_id TEXT PRIMARY KEY,
                project_id TEXT,
                goal TEXT NOT NULL,
                status TEXT NOT NULL,
                plan_json TEXT NOT NULL,
                results_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_tasks (
                task_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                project_id TEXT,
                agent_id TEXT NOT NULL,
                title TEXT NOT NULL,
                instruction TEXT NOT NULL,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                result TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


init_orchestration_db()


def update_agent_run(
    run_id: str,
    status: str,
    plan: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> None:
    stamp = now_iso()
    with db_connection() as conn:
        conn.execute(
            """
            INSERT INTO agent_runs
                (run_id, project_id, goal, status, plan_json, results_json,
                 created_at, updated_at)
            VALUES (?, NULL, '', ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                status = excluded.status,
                plan_json = excluded.plan_json,
                results_json = excluded.results_json,
                updated_at = excluded.updated_at
            """,
            (
                run_id,
                status,
                json.dumps(plan, ensure_ascii=False),
                json.dumps(results, ensure_ascii=False),
                stamp,
                stamp,
            ),
        )
        conn.commit()


def create_agent_run(
    run_id: str,
    project_id: str | None,
    goal: str,
    plan: list[dict[str, Any]],
) -> None:
    stamp = now_iso()
    with db_connection() as conn:
        conn.execute(
            """
            INSERT INTO agent_runs
                (run_id, project_id, goal, status, plan_json, results_json,
                 created_at, updated_at)
            VALUES (?, ?, ?, 'planned', ?, '[]', ?, ?)
            """,
            (
                run_id,
                project_id,
                goal,
                json.dumps(plan, ensure_ascii=False),
                stamp,
                stamp,
            ),
        )
        for item in plan:
            conn.execute(
                """
                INSERT INTO agent_tasks
                    (task_id, run_id, project_id, agent_id, title, instruction,
                     status, attempts, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?)
                """,
                (
                    item["task_id"],
                    run_id,
                    project_id,
                    item["agent_id"],
                    item["title"],
                    item["instruction"],
                    stamp,
                    stamp,
                ),
            )
        conn.commit()


def update_agent_task(
    task_id: str,
    status: str,
    attempts: int,
    result: str = "",
    error: str = "",
) -> None:
    with db_connection() as conn:
        conn.execute(
            """
            UPDATE agent_tasks
            SET status = ?, attempts = ?, result = ?, error = ?, updated_at = ?
            WHERE task_id = ?
            """,
            (status, attempts, result[:MAX_OUTPUT_CHARS], error[:3000],
             now_iso(), task_id),
        )
        conn.commit()


def get_project_agent_runs(project_id: str) -> dict[str, Any]:
    """Return project runs with live task statuses from the task database."""

    with db_connection() as conn:
        run_rows = conn.execute(
            """
            SELECT run_id, goal, status, plan_json, results_json,
                   created_at, updated_at
            FROM agent_runs
            WHERE project_id = ?
            ORDER BY created_at DESC
            LIMIT 20
            """,
            (project_id,),
        ).fetchall()

        task_rows = conn.execute(
            """
            SELECT task_id, run_id, agent_id, title, status, attempts,
                   result, error, created_at, updated_at
            FROM agent_tasks
            WHERE project_id = ?
            ORDER BY created_at ASC
            """,
            (project_id,),
        ).fetchall()

    tasks = [dict(row) for row in task_rows]
    task_map = {task["task_id"]: task for task in tasks}
    runs = []

    for row in run_rows:
        try:
            plan = json.loads(row["plan_json"] or "[]")
        except (TypeError, json.JSONDecodeError):
            plan = []

        try:
            results = json.loads(row["results_json"] or "[]")
        except (TypeError, json.JSONDecodeError):
            results = []

        synchronized_plan = []
        for item in plan:
            if not isinstance(item, dict):
                continue

            updated_item = dict(item)
            task = task_map.get(item.get("task_id"))
            if task and task["run_id"] == row["run_id"]:
                updated_item["status"] = task["status"]
                updated_item["attempts"] = task["attempts"]
                updated_item["error"] = task["error"] or None
                updated_item["result"] = task["result"] or None

            synchronized_plan.append(updated_item)

        runs.append({
            "run_id": row["run_id"],
            "goal": row["goal"],
            "status": row["status"],
            "plan": synchronized_plan,
            "results": results,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        })

    return {
        "project_id": project_id,
        "runs": runs,
        "tasks": tasks,
    }


async def ask_orchestrator_for_plan(
    goal: str,
    max_tasks: int,
    project_id: str | None,
) -> list[dict[str, Any]]:
    """Ask the model for a bounded, structured plan; validate every task."""
    planner_messages = [
        {
            "role": "system",
            "content": (
                "You are the DAEMIO Orchestrator. Decompose a user's project goal "
                "into a small, dependency-aware plan for the independent specialist "
                "agents. Return ONLY valid JSON with this schema: "
                '{"tasks":[{"agent_id":"one allowed agent id","title":"short title",'
                '"instruction":"specific actionable instruction"}]}. '
                f"Allowed agent ids: {', '.join(AGENT_ID_LIST)}. "
                f"Return between 1 and {max_tasks} tasks. "
                "Do not claim that tasks have been executed. "
                "Include governance/review where appropriate. "
                "Do not assign deployment or external publishing to an agent."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Project ID: {project_id or 'not specified'}\n"
                f"Goal: {goal}\n"
                "Create the execution plan."
            ),
        },
    ]

    result = await model_chat(planner_messages, use_tools=False)
    choices = result.get("choices") or []
    if not choices:
        raise HTTPException(
            status_code=502,
            detail="Orchestrator returned an empty planning response.",
        )

    content = str(
        (choices[0].get("message") or {}).get("content") or ""
    ).strip()

    # Accept a JSON object even if the provider wraps it in a code fence.
    content = re.sub(r"^\s*```(?:json)?\s*", "", content, flags=re.I)
    content = re.sub(r"\s*```\s*$", "", content)

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        logger.error("Planner returned invalid JSON: %s", content[:1500])
        raise HTTPException(
            status_code=502,
            detail="Orchestrator returned an invalid task plan. Please retry.",
        ) from exc

    raw_tasks = parsed.get("tasks") if isinstance(parsed, dict) else None
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise HTTPException(
            status_code=502,
            detail="Orchestrator did not provide any executable tasks.",
        )

    plan: list[dict[str, Any]] = []
    for raw in raw_tasks[:max_tasks]:
        if not isinstance(raw, dict):
            continue
        agent_id = str(raw.get("agent_id", "")).strip()
        title = str(raw.get("title", "")).strip()[:160]
        instruction = str(raw.get("instruction", "")).strip()[:6000]
        if agent_id not in SPECIALIST_AGENTS or not title or not instruction:
            continue
        plan.append(
            {
                "task_id": str(uuid.uuid4()),
                "agent_id": agent_id,
                "agent_name": SPECIALIST_AGENTS[agent_id]["name"],
                "title": title,
                "instruction": instruction,
                "status": "pending",
            }
        )

    if not plan:
        raise HTTPException(
            status_code=502,
            detail="The generated plan contained no valid specialist tasks.",
        )

    return plan


async def execute_specialist_task(
    task: dict[str, Any],
    goal: str,
    previous_results: list[dict[str, Any]],
    project_id: str | None,
) -> dict[str, Any]:
    """Run one specialist against the shared, restricted workspace tools."""
    agent = SPECIALIST_AGENTS[task["agent_id"]]
    context = json.dumps(previous_results[-6:], ensure_ascii=False)[:10000]
    specialist_instruction = f"""
You are acting as the {agent['name']} within the DAEMIO multi-agent team.

Your specialist mission:
{agent['mission']}

Overall project goal:
{goal}

Your assigned task:
{task['instruction']}

Project ID:
{project_id or "not specified"}

Results from earlier specialists:
{context}

Execution rules:
- Complete only your assigned task, while considering the overall goal.
- Use the available workspace tools when file operations are required.
- Inspect existing files before overwriting them.
- Do not delete files unless the user explicitly requested deletion.
- Do not claim tests, builds, research, or deployment occurred unless confirmed.
- Report what you completed, the files affected, and any blockers.
- Coordinate through clear written results; do not invent another agent's work.
"""
    answer, _messages, actions = await run_agent(
        user_message=specialist_instruction,
        history=[],
        mode="build" if task["agent_id"] in {"creation", "execution"} else "plan",
        personality=agent["personality"],
        project_id=project_id,
    )
    return {
        "task_id": task["task_id"],
        "agent_id": task["agent_id"],
        "agent_name": agent["name"],
        "title": task["title"],
        "status": "completed",
        "response": answer,
        "actions": actions,
    }


async def execute_project_run(
    goal: str,
    project_id: str | None,
    max_tasks: int,
) -> dict[str, Any]:
    """
    Orchestrate a project as bounded specialist tasks.
    Tasks are deliberately run sequentially so later agents can use earlier
    outputs and avoid concurrent writes to the same workspace files.
    """
    run_id = str(uuid.uuid4())
    plan = await ask_orchestrator_for_plan(goal, max_tasks, project_id)
    create_agent_run(run_id, project_id, goal, plan)

    results: list[dict[str, Any]] = []
    completed = 0
    failed = 0

    update_agent_run(run_id, "running", plan, results)

    for task in plan:
        attempts = 0
        last_error = ""
        task_result: dict[str, Any] | None = None

        while attempts <= MAX_TASK_RETRIES:
            attempts += 1
            update_agent_task(task["task_id"], "running", attempts)

            try:
                task_result = await execute_specialist_task(
                    task,
                    goal,
                    results,
                    project_id,
                )
                update_agent_task(
                    task["task_id"],
                    "completed",
                    attempts,
                    result=task_result["response"],
                )
                completed += 1
                break
            except HTTPException as exc:
                last_error = str(exc.detail)
                if attempts > MAX_TASK_RETRIES:
                    break
                await asyncio.sleep(min(attempts, 2))
            except Exception as exc:
                logger.exception("Specialist task failed: %s", task["task_id"])
                last_error = str(exc)
                if attempts > MAX_TASK_RETRIES:
                    break
                await asyncio.sleep(min(attempts, 2))

        if task_result is None:
            failed += 1
            task_result = {
                "task_id": task["task_id"],
                "agent_id": task["agent_id"],
                "agent_name": task["agent_name"],
                "title": task["title"],
                "status": "failed",
                "response": "",
                "actions": [],
                "error": last_error or "Task failed without a detailed error.",
            }
            update_agent_task(
                task["task_id"],
                "failed",
                attempts,
                error=task_result["error"],
            )

        results.append(task_result)
        update_agent_run(
            run_id,
            "completed" if failed == 0 and len(results) == len(plan) else "running",
            plan,
            results,
        )

    final_status = "completed" if failed == 0 else "completed_with_errors"
    update_agent_run(run_id, final_status, plan, results)

    return {
        "run_id": run_id,
        "project_id": project_id,
        "status": final_status,
        "goal": goal,
        "plan": plan,
        "results": results,
        "summary": {
            "planned_tasks": len(plan),
            "completed_tasks": completed,
            "failed_tasks": failed,
            "retry_limit_per_task": MAX_TASK_RETRIES,
        },
        "deployment_performed": False,
        "next_step": (
            "Review outputs, then run the controlled build/test operation. "
            "Deployment requires a separate explicit approval."
        ),
    }


@app.get("/agents")
async def list_specialist_agents(
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)
    return {
        "platform": "DAEMIO",
        "orchestrator": "DAEMIO CORE",
        "agents": [
            {
                "id": agent_id,
                "name": data["name"],
                "mission": data["mission"],
                "status": "configured",
            }
            for agent_id, data in SPECIALIST_AGENTS.items()
        ],
        "note": (
            "Configured specialist roles share the existing model provider and "
            "restricted workspace tools. They are not separate model instances."
        ),
    }


@app.post("/projects/execute")
async def project_execute(
    req: ProjectExecuteRequest,
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)
    project_id = req.project_id or str(uuid.uuid4())
    save_project(project_id, f"DAEMIO project {project_id}")

    result = await execute_project_run(
        goal=req.goal,
        project_id=project_id,
        max_tasks=req.max_tasks,
    )
    return {
        "status": "success",
        "platform": "DAEMIO",
        **result,
    }


@app.get("/projects/{project_id}/tasks")
async def project_tasks(
    project_id: str,
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)
    return get_project_agent_runs(project_id)


# ---------------------------------------------------------------------------
# Controlled build and test runner
# ---------------------------------------------------------------------------

BUILD_PROFILES: dict[str, list[str]] = {
    "python_compile": ["python", "-m", "compileall", "-q", "."],
    "pytest": ["python", "-m", "pytest", "-q"],
    "npm_build": ["npm", "run", "build"],
    "npm_test": ["npm", "test", "--", "--runInBand"],
}


@app.post("/workspace/build-test")
async def workspace_build_test(
    req: BuildTestRequest,
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)

    if not req.approved:
        raise HTTPException(
            status_code=403,
            detail=(
                "Build/test execution can run project code. Inspect the workspace "
                "and submit approved=true to authorize this operation."
            ),
        )

    if IS_VERCEL:
        raise HTTPException(
            status_code=501,
            detail=(
                "Local build/test execution is unavailable in this serverless "
                "deployment. Run the build/test pipeline in a dedicated CI runner."
            ),
        )

    command = BUILD_PROFILES[req.operation]

    if req.operation in {"npm_build", "npm_test"}:
        if not (WORKSPACE_DIR / "package.json").is_file():
            raise HTTPException(
                status_code=400,
                detail="No package.json was found in the DAEMIO workspace.",
            )

    if req.operation == "pytest":
        if not any(WORKSPACE_DIR.rglob("test_*.py")) and not any(
            WORKSPACE_DIR.rglob("*_test.py")
        ):
            raise HTTPException(
                status_code=400,
                detail="No Python test files were found in the workspace.",
            )

    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(WORKSPACE_DIR),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env={
                **os.environ,
                "PYTHONDONTWRITEBYTECODE": "1",
            },
        )
        try:
            output_bytes, _ = await asyncio.wait_for(
                process.communicate(),
                timeout=min(req.timeout_seconds, BUILD_TIMEOUT_SECONDS),
            )
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            raise HTTPException(
                status_code=504,
                detail="Build/test operation exceeded its time limit.",
            )

        output = output_bytes.decode("utf-8", errors="replace")[-12000:]
        return {
            "status": "passed" if process.returncode == 0 else "failed",
            "operation": req.operation,
            "command": command,
            "exit_code": process.returncode,
            "output": output,
            "workspace": str(WORKSPACE_DIR),
            "note": (
                "The command ran in the workspace directory with a timeout. "
                "This is not an OS-level sandbox; only run code you trust."
            ),
        }

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Required executable not found: {command[0]}",
        ) from exc


@app.get("/orchestration/health")
async def orchestration_health(
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)
    return {
        "ok": True,
        "orchestrator": "configured",
        "specialist_agent_count": len(SPECIALIST_AGENTS),
        "task_retry_limit": MAX_TASK_RETRIES,
        "max_tasks_per_run": MAX_PROJECT_TASKS,
        "build_test_profiles": list(BUILD_PROFILES.keys()),
        "deployment_requires_explicit_approval": True,
        "limitations": [
            "Specialist roles currently share one configured model provider.",
            "Tasks execute sequentially to reduce workspace write conflicts.",
            "Build/test commands execute project code and are not OS-sandboxed.",
            "Deployment is a separate Netlify endpoint and requires approval.",
        ],
    }



# ---------------------------------------------------------------------------
# Local entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("DAEMIO_RELOAD", "false").lower() == "true",
    )