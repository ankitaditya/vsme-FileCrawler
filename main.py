from fastapi import FastAPI, Depends, HTTPException, Header, Request, UploadFile, Form, File
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.openapi.utils import get_openapi
from pydantic import BaseModel
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
import json
import redis
from urllib.parse import unquote
import shutil
import os
import time

# ---------------- EXISTING IMPORTS ----------------
from vsme_file_crawler.local_indexer import CosmosIndexer
from vsme_file_crawler.azure_foundry_embedding import azure_foundry_embedding_function
from vsme_file_crawler.prompt_engine import Prompt
from dotenv import load_dotenv

load_dotenv()
security = HTTPBearer()

ENV = os.getenv("ENV", "dev")

# ---------------- FASTAPI APP ----------------
app = FastAPI(
    title="VSME Chat + File API",
    version="1.1",
    docs_url="/docs" if ENV == "dev" else None,
    redoc_url="/redoc" if ENV == "dev" else None,
    openapi_url="/openapi.json" if ENV == "dev" else None,
    # servers=[
    #     {
    #         "url": "https://kg-ndc-agent-api-1-bcfwbygtbchja0e4.canadacentral-01.azurewebsites.net",
    #         "description": "Production"
    #     }
    # ],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost",
        "kg-ndc-agent-api-1.azurewebsites.net",
        "kg-ndc-agent-api-1-bcfwbygtbchja0e4.canadacentral-01.azurewebsites.net",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)




# ---------------- REDIS ----------------
redis_client = redis.Redis(
    host='vsme-cache-1.redis.cache.windows.net',      # replace with your Redis host
    port=6380,
    password='XArDRW1pZzPa0Niqpps319bI7otf64XOAAzCaHJu9LQ=',
    ssl=True,
    decode_responses=True
)
SESSION_TTL = 60 * 60 * 24  # 24h

def load_session(session_id: str) -> List[Dict]:
    raw = redis_client.get(f"vsme:session:{session_id}")
    return json.loads(raw) if raw else []

def save_session(session_id: str, turns: List[Dict]):
    redis_client.set(f"vsme:session:{session_id}", json.dumps(turns), ex=SESSION_TTL)

# ---------------- AUTH ----------------
API_KEYS = {"vsme-dev-key"}

def require_api_key(
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    key = credentials.credentials
    if key not in API_KEYS:
        raise HTTPException(status_code=403, detail="Invalid API key")

# ---------------- RATE LIMIT ----------------
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.exception_handler(RateLimitExceeded)
def rate_limit_handler(_, exc):
    return PlainTextResponse("Rate limit exceeded", status_code=429)

# ---------------- INDEX CACHE ----------------
INDEX_CACHE: Dict[str, CosmosIndexer] = {}

def get_indexer(index_path: str, meta_path: str) -> CosmosIndexer:
    key = f"{index_path}:{meta_path}"
    if key not in INDEX_CACHE:
        embedder = azure_foundry_embedding_function()
        INDEX_CACHE[key] = CosmosIndexer(
            embedding_func=embedder,
            embedding_dim=3072,
        )
    return INDEX_CACHE[key]

# ---------------- HELPERS ----------------
def build_context(results, memory):
    res = "\n".join(
        f"path: {r.get('path')}\nrange: {json.dumps(r.get('range'))}\ntext: {r.get('text_content')}"
        for r in results
    )
    mem = "\n".join(f"USER: {m['user']}\nBOT: {m['bot']}" for m in memory)
    return f"{res}\n\nConversationHistory:\n{mem}"

def build_prompt(context, language, apply_safety):
    safety = ""
    if apply_safety:
        safety = (
            "\n## SAFETY\n"
            "- Do not hallucinate.\n"
            "- If context is insufficient, say \"I don't know\".\n"
        )
    return (
        "##SYSTEM\n"
        "You are a Virtual Subject Matter Expert (vSME).\n"
        "Use ONLY the provided CONTEXT.\n\n"
        "Reply only with step-by-step instructions.\n\n"
        f"{context}\n\n"
        "##CONSTRAINTS\n"
        "- Cite sources (page/timestamp).\n"
        f"- Answer in {language}.\n"
        f"{safety}\n\n"
        "Now answer the user's query.\n"
    )

# ---------------- MODELS ----------------
class ContentPart(BaseModel):
    type: str
    text: str


class UIMessage(BaseModel):
    id: str
    role: str
    content: List[ContentPart]
    createdAt: Optional[datetime] = None
    attachments: Optional[List[Any]] = []
    metadata: Optional[Dict[str, Any]] = {}


class ChatRequestPayload(BaseModel):
    session_id: str
    index_path: str
    meta_path: str
    language: str = "English"
    top_k: int = 3
    apply_safety: bool = True

    messages: List[UIMessage]

    # Make these OPTIONAL (important)
    id: Optional[str] = None
    trigger: Optional[str] = None
    tools: Dict[str, Any] = {}
    metadata: Dict[str, Any] = {}

class CopilotChatRequestPayload(BaseModel):
    text: str

# ---------------- MEDIA ROOT ----------------
MEDIA_ROOT = Path("data/input").resolve()
MEDIA_ROOT.mkdir(parents=True, exist_ok=True)

# ---------------- FILE MANAGER MODELS ----------------
class FileItem(BaseModel):
    name: str
    path: str
    isDirectory: bool
    size: Optional[int] = 0
    updatedAt: Optional[str] = None

# ---------------- FILE MANAGER ENDPOINTS ----------------

@app.get("/api/files", response_model=List[FileItem])
def list_files(path: str = "/", _=Depends(require_api_key)):
    """
    List files and folders in the given directory.
    
    - `path`: Relative path from MEDIA_ROOT
    
    Returns a list of FileItem objects.
    """
    abs_path = (MEDIA_ROOT / unquote(path).lstrip("/")).resolve()
    if not str(abs_path).startswith(str(MEDIA_ROOT)):
        raise HTTPException(403, "Access denied")
    if not abs_path.exists():
        raise HTTPException(404, "Folder not found")
    items = []
    for p in abs_path.iterdir():
        stat = p.stat()
        items.append(FileItem(
            name=p.name,
            path=str(p.relative_to(MEDIA_ROOT)),
            isDirectory=p.is_dir(),
            size=stat.st_size if p.is_file() else 0,
            updatedAt=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stat.st_mtime))
        ))
    return items

@app.post("/api/files/upload")
def upload_files(path: str = Form("/"), files: List[UploadFile] = [], _=Depends(require_api_key)):
    """
    Upload one or more files to the specified directory.
    
    - `path`: Relative path from MEDIA_ROOT
    - `files`: List of files to upload

    Returns success status.
    """
    dest_dir = (MEDIA_ROOT / unquote(path).lstrip("/")).resolve()
    if not str(dest_dir).startswith(str(MEDIA_ROOT)):
        raise HTTPException(403)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        dest_path = dest_dir / f.filename
        with open(dest_path, "wb") as out_file:
            shutil.copyfileobj(f.file, out_file)
    return {"success": True}

@app.post("/api/files/createFolder")
def create_folder(path: str = Form(...), folder_name: str = Form(...), _=Depends(require_api_key)):
    """
    Create a new folder in the specified directory.

    - `path`: Relative path from MEDIA_ROOT
    - `folder_name`: Name of the new folder
    
    Returns success status.
    """
    folder_path = (MEDIA_ROOT / unquote(path).lstrip("/") / folder_name).resolve()
    if not str(folder_path).startswith(str(MEDIA_ROOT)):
        raise HTTPException(403)
    folder_path.mkdir(parents=True, exist_ok=True)
    return {"success": True, "name": folder_name, "path": str(folder_path.relative_to(MEDIA_ROOT))}

@app.post("/api/files/delete")
def delete_files(paths: List[str], _=Depends(require_api_key)):
    """
    Delete one or more files or folders.

    - `paths`: List of relative paths from MEDIA_ROOT to delete
    
    Returns success status.
    """
    for p in paths:
        abs_path = (MEDIA_ROOT / unquote(p).lstrip("/")).resolve()
        if not str(abs_path).startswith(str(MEDIA_ROOT)) or not abs_path.exists():
            continue
        if abs_path.is_dir():
            shutil.rmtree(abs_path)
        else:
            abs_path.unlink()
    return {"success": True}

@app.post("/api/files/rename")
def rename_file(path: str = Form(...), new_name: str = Form(...), _=Depends(require_api_key)):
    """
    Rename a file or folder.

    - `path`: Relative path from MEDIA_ROOT
    - `new_name`: New name for the file or folder

    Returns success status and new path.
    """
    abs_path = (MEDIA_ROOT / unquote(path).lstrip("/")).resolve()
    if not str(abs_path).startswith(str(MEDIA_ROOT)) or not abs_path.exists():
        raise HTTPException(404)
    new_path = abs_path.parent / new_name
    abs_path.rename(new_path)
    return {"success": True, "path": str(new_path.relative_to(MEDIA_ROOT))}

@app.get("/api/files/download")
def download_file(path: str, _=Depends(require_api_key)):
    """
    Download a file from the specified path.

    - `path`: Relative path from MEDIA_ROOT
    
    Returns the file as a response.
    """
    abs_path = (MEDIA_ROOT / unquote(path).lstrip("/")).resolve()
    if not str(abs_path).startswith(str(MEDIA_ROOT)) or not abs_path.exists():
        raise HTTPException(404)
    return FileResponse(abs_path, filename=abs_path.name)

# ---------------- MEDIA PROXY ----------------
@app.get("/api/media")
def media_proxy(path: str, _=Depends(require_api_key)):
    """
    Proxy to serve media files from MEDIA_ROOT.
    
    - `path`: Relative path from MEDIA_ROOT
    
    Returns the file as a response.
    """

    safe = (MEDIA_ROOT / unquote(path).lstrip("/")).resolve()
    if not str(safe).startswith(str(MEDIA_ROOT)) or not safe.exists():
        raise HTTPException(404)
    return FileResponse(safe)
# ---------------- CHAT HELPERS ----------------


def sse_event(event: str, data: dict):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"

def extract_user_text(messages: List[UIMessage]) -> str | None:
    for msg in reversed(messages):
        if msg.role == "user":
            for part in msg.content:
                if part.type == "text":
                    return part.text
    return None


# ---------------- CHAT ENDPOINTS ----------------
@app.post("/api/chat")
def chat(req: ChatRequestPayload):
    """
    Handles chat requests using vector search + LLM.

    - Requires Bearer API key
    - Maintains session memory in Redis
    - Returns final LLM answer
    """
    # 1. Extract user message
    query = extract_user_text(req.messages)
    if not query:
        raise HTTPException(400, "No user message found")

    # 2. Load memory
    session = load_session(req.session_id)
    memory = [
        {"user": t["user"], "bot": t["final_answer"]}
        for t in session
    ]

    # 3. Vector search
    indexer = get_indexer(req.index_path, req.meta_path)
    results = indexer.search(query, top_k=req.top_k)

    # 4. Prompt
    context = build_context(results, memory)
    prompt_text = build_prompt(
        context=context,
        language=req.language,
        apply_safety=req.apply_safety,
    )

    # 5. LLM call
    p = Prompt(prompt_text)
    answer = p(query).to_dict()["raw"]["choices"][0]["message"]["content"]

    # 6. Save turn
    session.append({
        "user": query,
        "final_answer": answer,
        "results": results,
        "context": context,
    })
    save_session(req.session_id, session)

    # 7. REQUIRED RESPONSE SHAPE for useLocalRuntime
    return {
        "text": answer
    }

@app.post("/api/ask_vsme")
def ask_vsme(req: CopilotChatRequestPayload):
    """
    Handles chat requests using vector search + LLM.

    - Requires Bearer API key
    - Maintains session memory in Redis
    - Returns final LLM answer
    """
    # 1. Extract user message
    query = req.text
    if not query:
        raise HTTPException(400, "No user message found")

    # 2. Load memory
    session = load_session("global_session")
    memory = [
    ]

    # 3. Vector search
    indexer = get_indexer("vsme_index", "vsme_meta")
    results = indexer.search(query, top_k=3)

    # 4. Prompt
    context = build_context(results, memory)
    prompt_text = build_prompt(
        context=context,
        language="English",
        apply_safety=True,
    )

    # 5. LLM call
    p = Prompt(prompt_text)
    answer = p(query).to_dict()["raw"]["choices"][0]["message"]["content"]

    # 6. Save turn
    session.append({
        "user": query,
        "final_answer": answer,
        "results": results,
        "context": context,
    })
    save_session("global_session", session)

    # 7. REQUIRED RESPONSE SHAPE for useLocalRuntime
    return answer

# ---------------- FILE PREVIEW + MANAGEMENT ----------------

# Base upload directory
BASE_DIR = MEDIA_ROOT
# if not os.path.exists(BASE_DIR):
#     os.makedirs(BASE_DIR)

# Pydantic Model for folder creation
class CreateFolderRequest(BaseModel):
    name: str
    parentId: str | None = None  # Optional parent folder

# 📁 Create a Folder
@app.post("/folder")
def create_folder(request: CreateFolderRequest):
    """
    Create a folder using JSON payload.
    """
    # Resolve folder path
    parent_path = request.parentId or ""
    folder_path = os.path.join(BASE_DIR, parent_path, request.name)

    # Check if folder already exists
    if os.path.exists(folder_path):
        raise HTTPException(status_code=400, detail="Folder already exists")

    # Create folder
    try:
        os.makedirs(folder_path, exist_ok=True)
        return {"message": f"Folder '{request.name}' created successfully", "path": folder_path}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class FileSystemItem(BaseModel):
    name: str
    isDirectory: bool
    path: str
    size: int = None
    mimeType: str = None


# Utility: List files/folders
import os

def list_items(base_path: str) -> List[dict]:
    """
    List files and directories under the given base path.
    Appends '/' at the start of paths and generates preview URLs.
    """
    items = []
    for root, dirs, files in os.walk(base_path):
        for name in dirs + files:
            # Full path and relative path
            full_path = os.path.join(root, name)
            relative_path = os.path.relpath(full_path, BASE_DIR)

            # Add '/' at the start of the path
            formatted_path = f"/{relative_path.replace(os.path.sep, '/')}"  

            # Generate file preview URL if it's a file
            preview_url = None
            if os.path.isfile(full_path):  # Skip unsupported files
                preview_url = "/preview"+formatted_path

            # Append file/folder details to the list
            items.append({
                "name": name,
                "isDirectory": os.path.isdir(full_path),
                "path": formatted_path,  # Path starts with '/'
                "size": os.path.getsize(full_path) if os.path.isfile(full_path) else None,
                "filePreviewPath": preview_url  # Optional preview URL for supported files
            })
    return items


@app.get("/preview/{file_path:path}")
def preview_file(file_path: str):
    """
    Provides file previews by serving the file from disk.
    - `file_path` is the relative path to the file within BASE_DIR.
    """
    # Resolve the absolute file path
    absolute_path = BASE_DIR / file_path

    # Check if the file exists and is a file
    if not absolute_path.exists() or not absolute_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    # Optionally: Prevent serving unsupported file types
    unsupported_extensions = [".js"]
    if absolute_path.suffix in unsupported_extensions:
        raise HTTPException(status_code=400, detail="File type not supported for preview")

    # Serve the file
    return FileResponse(absolute_path, filename=absolute_path.name)

# 📂 Get All Files/Folders
@app.get("/")
def get_items(path: str = ""):
    directory = os.path.join(BASE_DIR, path)
    if not os.path.exists(directory):
        raise HTTPException(status_code=404, detail="Path not found")
    return list_items(directory)


# ⬆️ Upload a File

@app.post("/upload")
def upload_file(file: UploadFile = File(...), target_path: Optional[str] = Form("")):
    """
    Upload a file to the specified target directory.
    - `file`: The file being uploaded.
    - `target_path`: The relative path where the file should be uploaded.
    """
    # Resolve target directory
    upload_dir = BASE_DIR / target_path
    upload_dir.mkdir(parents=True, exist_ok=True)  # Create directory if it doesn't exist

    # Save the uploaded file
    file_location = upload_dir / file.filename
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {"message": f"File '{file.filename}' uploaded successfully", "path": str(file_location)}

# 📋 Copy File(s) or Folder(s)
@app.post("/copy")
def copy_item(source: str = Form(...), destination: str = Form(...)):
    src = BASE_DIR / source
    dest = BASE_DIR / destination / src.name
    if not src.exists():
        raise HTTPException(status_code=404, detail="Source not found")
    if dest.exists():
        raise HTTPException(status_code=400, detail="Destination already exists")
    if src.is_dir():
        shutil.copytree(src, dest)
    else:
        shutil.copy2(src, dest)
    return {"message": "Item copied successfully", "destination": str(dest)}


# 📤 Move File(s) or Folder(s)
@app.put("/move")
def move_item(source: str = Form(...), destination: str = Form(...)):
    src = BASE_DIR / source
    dest = BASE_DIR / destination / src.name
    if not src.exists():
        raise HTTPException(status_code=404, detail="Source not found")
    shutil.move(src, dest)
    return {"message": "Item moved successfully", "destination": str(dest)}


# ✏️ Rename a File or Folder
@app.patch("/rename")
def rename_item(source: str = Form(...), new_name: str = Form(...)):
    src = BASE_DIR / source
    new_path = src.parent / new_name
    if not src.exists():
        raise HTTPException(status_code=404, detail="Source not found")
    src.rename(new_path)
    return {"message": "Item renamed successfully", "new_path": str(new_path)}


# 🗑️ Delete File(s) or Folder(s)
@app.delete("/")
def delete_item(paths: List[str]):
    for path in paths:
        target = BASE_DIR / path
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Path '{path}' not found")
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    return {"message": "Item(s) deleted successfully"}


# ⬇️ Download File(s) or Folder(s)
@app.get("/download/{path:path}")
def download_file(path: str):
    target = os.path.join(BASE_DIR, path.lstrip("/"))
    if not os.path.exists(target):
        raise HTTPException(status_code=404, detail="File/Folder not found")
    if os.path.isfile(target):
        return FileResponse(target, filename=target)
    # If it's a folder, zip it and send
    # Assuming target is a string representing the path
    zip_path = target + ".zip"
    with zipfile.ZipFile(zip_path, "w") as zipf:
        for root, _, files in os.walk(target):
            for file in files:
                full_path = os.path.join(root, file)
                arcname = os.path.relpath(full_path, os.path.dirname(target))
                zipf.write(full_path, arcname=arcname)
    return FileResponse(zip_path, filename=os.path.basename(zip_path))

# def custom_openapi():
#     if app.openapi_schema:
#         return app.openapi_schema
    
#     # 1. Generate default OAS 3.1 schema
#     openapi_schema = get_openapi(
#         title="VSME Chat + File API",
#         version="1.1",
#         description="Custom schema for OpenAPI 2.0 compatibility",
#         routes=app.routes,
#     )
    
#     # 2. Manual downgrade to version 2.0
#     # Note: Full conversion is complex; this sets the version key.
#     # For full compatibility (e.g. for GCP Gateway), you may need 
#     # to move 'components/schemas' to 'definitions'.
#     openapi_schema["swagger"] = "2.0"
#     if "openapi" in openapi_schema:
#         del openapi_schema["openapi"]
    
#     # Optional: Basic structural mapping for Swagger 2.0
#     if "components" in openapi_schema:
#         openapi_schema["definitions"] = openapi_schema["components"].get("schemas", {})
#         # Note: 2.0 does not support 'components' object or 'servers'
#         del openapi_schema["components"]

#     app.openapi_schema = openapi_schema
#     return app.openapi_schema

# app.openapi = custom_openapi