from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List

TEXT_EXTS = {".md", ".txt", ".py", ".yaml", ".yml", ".json", ".toml", ".rst"}


def read_skill_files(skill_dir: str | Path, max_chars_per_file: int = 60000) -> str:
    root = Path(skill_dir)
    if not root.exists():
        raise FileNotFoundError(f"skill_dir does not exist: {root}")

    chunks: List[str] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in TEXT_EXTS:
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except Exception as exc:
                text = f"<read error: {exc}>"

            if len(text) > max_chars_per_file:
                text = text[:max_chars_per_file] + "\n...[TRUNCATED]..."

            rel = path.relative_to(root)
            chunks.append(f"\n\n===== FILE: {rel} =====\n{text}")

    if not chunks:
        raise ValueError(f"No supported text/code files found in {root}")

    return "\n".join(chunks)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(obj, "model_dump"):
        data = obj.model_dump()
    else:
        data = obj
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json|python)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _remove_thinking_blocks(text: str) -> str:
    # Qwen-style explicit thinking block.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)

    # Common natural-language reasoning prefaces. Keep the final JSON if present.
    markers = [
        "Final JSON:",
        "Final answer:",
        "Here is the JSON:",
        "Here is the valid JSON:",
        "```json",
    ]
    low = text.lower()
    best = -1
    for m in markers:
        idx = low.rfind(m.lower())
        if idx > best:
            best = idx
    if best >= 0:
        text = text[best:]
    return text.strip()


def _balanced_json_candidates(text: str) -> List[str]:
    """Return all balanced {...} substrings, from longest/latest likely candidates."""
    candidates: List[str] = []
    stack: List[int] = []
    in_str = False
    escape = False

    for i, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
        elif ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            start = stack.pop()
            if not stack:
                candidates.append(text[start : i + 1])

    # Prefer later and longer candidates. LLM often puts a bad schema example in reasoning,
    # then a better final JSON near the end.
    candidates = sorted(set(candidates), key=lambda s: (text.rfind(s), len(s)), reverse=True)
    return candidates


def _preclean_json_like(candidate: str) -> str:
    candidate = _strip_code_fence(candidate)

    # Remove JS-style comments.
    candidate = re.sub(r"//.*?$", "", candidate, flags=re.MULTILINE)
    candidate = re.sub(r"/\*.*?\*/", "", candidate, flags=re.DOTALL)

    # Remove trailing commas before } or ].
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)

    # Some models emit Python None/True/False inside otherwise JSON-like text.
    candidate = re.sub(r"\bNone\b", "null", candidate)
    candidate = re.sub(r"\bTrue\b", "true", candidate)
    candidate = re.sub(r"\bFalse\b", "false", candidate)
    return candidate.strip()


def _replace_ellipsis(obj: Any) -> Any:
    if obj is Ellipsis:
        return None
    if isinstance(obj, dict):
        return {str(k): _replace_ellipsis(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_replace_ellipsis(x) for x in obj]
    if isinstance(obj, tuple):
        return [_replace_ellipsis(x) for x in obj]
    return obj


def _parse_candidate(candidate: str) -> Dict[str, Any]:
    cleaned = _preclean_json_like(candidate)

    # Strict JSON first.
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return _replace_ellipsis(obj)
    except Exception:
        pass

    # Python-literal fallback catches {'x': [...]} and other model outputs.
    # It may create Ellipsis objects; these are normalized later.
    py_like = cleaned
    py_like = re.sub(r"\btrue\b", "True", py_like)
    py_like = re.sub(r"\bfalse\b", "False", py_like)
    py_like = re.sub(r"\bnull\b", "None", py_like)
    try:
        obj = ast.literal_eval(py_like)
        if isinstance(obj, dict):
            return _replace_ellipsis(obj)
    except Exception:
        pass

    raise ValueError("candidate is not parseable as JSON or Python dict")


def extract_json_object(text: str) -> Dict[str, Any]:
    """Extract a JSON object from an LLM response.

    This is intentionally tolerant because local Qwen models may return:
    1. a reasoning preface before the JSON;
    2. markdown fences;
    3. Python-like dicts;
    4. placeholders such as [...].

    The function returns a dict and leaves semantic validation to Pydantic/parser.py.
    """
    original = text or ""
    text = _remove_thinking_blocks(_strip_code_fence(original))

    errors: List[str] = []

    # First, try the whole response.
    try:
        return _parse_candidate(text)
    except Exception as exc:
        errors.append(str(exc))

    # Then scan all balanced JSON candidates.
    candidates = _balanced_json_candidates(text)
    for candidate in candidates:
        try:
            return _parse_candidate(candidate)
        except Exception as exc:
            errors.append(str(exc))
            continue

    # Last chance: scan original text, in case we cut away too much.
    for candidate in _balanced_json_candidates(original):
        try:
            return _parse_candidate(candidate)
        except Exception as exc:
            errors.append(str(exc))
            continue

    raise ValueError(
        "No parseable JSON object found in LLM response. "
        f"First 2000 chars: {original[:2000]!r}. "
        f"Parser errors: {errors[-5:]}"
    )
