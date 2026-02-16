"""
SME Prompt Engine — Full Version (Azure OpenAI)
Features:
✔ Prompt versioning using SHA-256 hash
✔ Strict .env validation
✔ Real Azure OpenAI Chat Completions
✔ Chaining / path lineage for auditability (DAG-like execution graph)
✔ Full raw response + usage tracking in `Result`
✔ Simple string-like usage: p("message")
✔ Optional file input via file_url
✔ Exportable prompt JSON definition
"""

import os  
import json  
import hashlib  
import warnings  
from dataclasses import dataclass, field, asdict  
from datetime import datetime  
from typing import Optional, Dict, List, Any  
from dotenv import load_dotenv  
  
from openai import OpenAI  
  
def get_openai_client() -> OpenAI:  
    """Initializes and returns a singleton Azure OpenAI client."""  
    load_dotenv()  
    REQUIRED_ENV = ["AZURE_OPENAI_API_BASE", "AZURE_OPENAI_KEY", "AZURE_OPENAI_DEPLOYMENT"]  
    _missing = [k for k in REQUIRED_ENV if not os.getenv(k)]  
    if _missing:  
        raise ValueError(f"Missing required fields in environment variables: {', '.join(_missing)}")  
    azure_endpoint = os.getenv("AZURE_OPENAI_API_BASE")  
    azure_key = os.getenv("AZURE_OPENAI_KEY")  
    client = OpenAI(  
        base_url=azure_endpoint,  
        api_key=azure_key  
    )  
    return client  
  
# ==============================================================================  
  
@dataclass  
class Result:  
    """Stores LLM response + metadata + lineage graph."""  
    prompt_version: str  
    user_input: str  
    response: str  
    model: str  
    params: Dict[str, Any]  
    timestamp: datetime = field(default_factory=datetime.utcnow)  
    path: List[Dict[str, Any]] = field(default_factory=list)  
    raw: Dict[str, Any] = field(default_factory=dict)  
    usage: Dict[str, Any] = field(default_factory=dict)  
  
    def next(self, prompt: "Prompt", new_input: str):  
        """Chain execution to next prompt, preserving lineage and version history."""  
        return prompt(new_input, previous=self)  
  
    def to_dict(self) -> Dict[str, Any]:  
        data = asdict(self)  
        data["timestamp"] = self.timestamp.isoformat()  
        return data  
  
# ==============================================================================  
  
@dataclass  
class Prompt:  
    """Creates a version-controlled prompt with real Azure execution."""  
    text: str  
    deployment: Optional[str] = None  
    temperature: float = 0.7  
    max_tokens: int = 1024  
    top_p: Optional[float] = None  
    stop: Optional[List[str]] = None  
    metadata: Dict[str, Any] = field(default_factory=dict)  
    tags: List[str] = field(default_factory=list)  
    created_at: datetime = field(default_factory=datetime.utcnow)  
    version: str = field(init=False)  
  
    def __post_init__(self):  
        if not self.text or not self.text.strip():  
            raise ValueError("Prompt text cannot be empty.")  
        self.version = self._compute_version()  
  
    def _compute_version(self) -> str:  
        sig = hashlib.sha256(  
            f"{self.text}|{self.temperature}|{self.max_tokens}|{json.dumps(self.metadata, sort_keys=True)}".encode()  
        ).hexdigest()  
        return sig[:12]  # short stable version ID  
  
    # MAIN INVOCATION → behaves like a string  
    def __call__(  
        self,  
        user_input: str,  
        *,  
        previous: Optional[Result] = None,  
        file_url: Optional[str] = None,  
        extra_params: Optional[Dict[str, Any]] = None,  
    ) -> Result:  
        if not user_input or not user_input.strip():  
            raise ValueError("User input cannot be empty.")  
        model = self.deployment or os.getenv("AZURE_OPENAI_DEPLOYMENT") or "gpt-4.1"  
        client = get_openai_client()  
        params = {  
            "temperature": self.temperature,  
            "max_tokens": self.max_tokens,  
        }  
        if self.top_p is not None:  
            params["top_p"] = self.top_p  
        if self.stop:  
            params["stop"] = self.stop  
        if extra_params:  
            params.update(extra_params)  
        user_message = user_input.strip()  
        if file_url:  
            user_message += f"\n\n[FILE_CONTEXT_URL]: {file_url}"  
        messages = [  
            {"role": "system", "content": self.text.strip()},  
            {"role": "user", "content": user_message},  
        ]  
        try:  
            resp = client.chat.completions.create(  
                model=model,  
                messages=messages,  
                **params  
            )  
        except Exception as e:  
            raise RuntimeError(f"Azure OpenAI call failed: {e}")  
  
        # Adapt to OpenAI Python SDK v1 response  
        raw = resp.model_dump() if hasattr(resp, "model_dump") else resp._to_dict() if hasattr(resp, "_to_dict") else resp.__dict__  
        try:  
            content = resp.choices[0].message.content  
        except Exception:  
            content = str(raw)  
        usage = getattr(resp, "usage", raw.get("usage", {}))  
  
        lineage = []  
        if previous:  
            lineage = previous.path + [  
                {  
                    "prompt_version": previous.prompt_version,  
                    "input": previous.user_input,  
                    "output": previous.response,  
                    "timestamp": previous.timestamp.isoformat(),  
                }  
            ]  
        return Result(  
            prompt_version=self.version,  
            user_input=user_input,  
            response=content,  
            model=model,  
            params=params,  
            path=lineage,  
            raw=raw,  
            usage=usage,  
        )  
  
    def stream(  
        self,  
        user_input: str,  
        *,  
        file_url: Optional[str] = None,  
        extra_params: Optional[Dict[str, Any]] = None,  
    ):  
        model = self.deployment or os.getenv("AZURE_OPENAI_DEPLOYMENT") or "gpt-4.1"  
        client = get_openai_client()  
        params = {  
            "temperature": self.temperature,  
            "max_tokens": self.max_tokens,  
            "stream": True  
        }  
        if self.top_p is not None:  
            params["top_p"] = self.top_p  
        if self.stop:  
            params["stop"] = self.stop  
        if extra_params:  
            params.update(extra_params)  
        user_message = user_input.strip()  
        if file_url:  
            user_message += f"\n\n[FILE_CONTEXT_URL]: {file_url}"  
        messages = [  
            {"role": "system", "content": self.text.strip()},  
            {"role": "user", "content": user_message},  
        ]  
        try:  
            resp = client.chat.completions.create(  
                model=model,  
                messages=messages,  
                **params  
            )  
        except Exception as e:  
            raise RuntimeError(f"Azure OpenAI streaming call failed: {e}")  
    
        for chunk in resp:  
            if getattr(chunk, "choices", None) and len(chunk.choices) > 0:  
                delta = getattr(chunk.choices[0], "delta", None)  
                content = getattr(delta, "content", None) if delta else None  
                if content:  
                    yield content  
  
    def export(self, path: str, return_dict: bool = False) -> Optional[Dict[str, Any]]:  
        """Write prompt definition to JSON file for version registry / signatures."""  
        data = {  
            "text": self.text,  
            "temperature": self.temperature,  
            "max_tokens": self.max_tokens,  
            "metadata": self.metadata,  
            "tags": self.tags,  
            "version": self.version,  
            "created_at": self.created_at.isoformat(),  
        }  
        if return_dict:  
            return data  
        with open(path, "w") as f:  
            json.dump(data, f, indent=2)  
        return path  