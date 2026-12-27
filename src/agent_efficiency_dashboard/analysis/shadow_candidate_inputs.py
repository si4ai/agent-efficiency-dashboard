"""build shadow inputs for bundled #1665 candidate classifiers from aed sources.

Each builder reproduces the text layout the candidate was trained on, as far as
the transcript or priors statements aed already reads allow:

- aed_semantic_thrash: 5-step work windows (META header plus S1..S5 lines).
- aed_skill_relevance: SKILL / SKILL_SUMMARY / USER_PROMPT for each skill load.
- aed_cli_error_quality: META header, ERROR, COMMAND for each failed tool result.
- aed_rework_attribution and aed_task_complexity: commit or PR text when a
  transcript record carries commit fields (subject plus files), plus commit or PR
  titles aed collected into its history (collected_change_records).
- aed_priors_dup_conflict: pair text with pair-local similarity features.
- aed_memory_decay: the prior, persona, memory, or skill statement text.

Transcript exports that keep only lengths (no command, result, or message text)
yield inputs with empty text fields; rows are still logged so the gap is visible.
"""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Any

from agent_efficiency_dashboard.analysis.shadow_candidates import proxy_status_quo
from agent_efficiency_dashboard.analysis.shadow_classifiers import (
    ShadowItem,
    _content_text,
    _is_user_record,
    _record_text,
)
from agent_efficiency_dashboard.collectors.transcripts import (
    _exit_codes,
    _flags,
    _load_transcript_file,
    _skill_name,
    _tool_name,
    normalize_record,
)
from agent_efficiency_dashboard.analysis.session_diagnostics import _expand

_FAIL_FLAGS = {"error", "failed", "failure", "traceback", "shell_nonzero", "rejected", "spawnerror"}


def redact(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"/home/[A-Za-z0-9_.-]+", "~", text)
    text = re.sub(r"C:\\users\\[A-Za-z0-9_.-]+", "~", text, flags=re.I)
    text = re.sub(r"C:/users/[A-Za-z0-9_.-]+", "~", text, flags=re.I)
    text = re.sub(r"(TOKEN\s*[=:]\s*[\'\"]?)[A-Za-z0-9_\-]{12,}", r"\1<redacted>", text, flags=re.I)
    text = re.sub(r"\b[A-Za-z0-9_\-]{32,}\b", "<redacted>", text)
    return re.sub(r"\s+", " ", text).strip()


def load_sessions(
    config: Any,
    *,
    paths: list[str] | None = None,
    project: str | None = None,
) -> list[list[dict[str, Any]]]:
    """raw record lists for the sessions aed sessions would read (read once per call)."""
    sources: list[tuple[str, str, dict[str, str]]] = []
    if paths:
        for path_text in paths:
            sources.append((path_text, project or "all", {}))
    else:
        for col in config.collectors:
            if col.type == "transcripts" and col.path:
                sources.append((col.path, col.project, dict(col.project_map)))
    sessions: list[list[dict[str, Any]]] = []
    for raw_path, default_project, project_map in sources:
        for path in _expand(raw_path):
            try:
                loaded = _load_transcript_file(path)
            except (OSError, ValueError):
                continue
            proj = project_map.get(path.stem, default_project)
            if project and proj != project:
                continue
            for _sid, recs, _run_at, _excerpt in loaded:
                sessions.append(recs)
    return sessions


def _event_kind(ev: dict[str, Any]) -> str:
    t = str(ev.get("t") or ev.get("type") or "").lower()
    if t in ("tu", "tool_use", "call", "tool_call", "function_call", "use"):
        return "use"
    if t in ("tr", "tool_result", "result", "function_call_output", "tool_result_block"):
        return "result"
    if t in ("user", "wake", "human") or _is_user_record(ev):
        return "user"
    return "other"


def _tool_input(ev: dict[str, Any]) -> dict[str, Any]:
    for key in ("input", "args", "arguments"):
        value = ev.get(key)
        if isinstance(value, dict):
            return value
        if isinstance(value, str) and value.startswith("{"):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                return parsed
    cmd = ev.get("cmd")
    if isinstance(cmd, dict):
        return cmd
    if isinstance(cmd, str) and cmd:
        if cmd.startswith("{"):
            try:
                parsed = json.loads(cmd)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                inner = parsed.get("arguments")
                if isinstance(inner, dict):
                    return inner
                return parsed
        return {"command": cmd}
    return {}


def _result_payload(ev: dict[str, Any]) -> Any:
    # err/error/stderr: compact exports that keep only the failure text of a result.
    for key in ("result", "content", "output", "text", "err", "error", "stderr"):
        if key in ev:
            return ev[key]
    inner = ev.get("message")
    if isinstance(inner, dict) and "content" in inner:
        return inner["content"]
    return None


def _result_text(ev: dict[str, Any]) -> str:
    payload = _result_payload(ev)
    if isinstance(payload, dict):
        for key in ("failure", "error", "success"):
            part = payload.get(key)
            if isinstance(part, dict):
                text = part.get("stderr") or part.get("stdout") or part.get("message") or ""
                if text:
                    return str(text)
            elif isinstance(part, str) and part:
                return part
    return _content_text(payload) if payload is not None else ""


def _failed(ev: dict[str, Any]) -> tuple[bool, Any]:
    codes = _exit_codes(ev)
    payload = _result_payload(ev)
    exit_code: Any = codes[-1] if codes else None
    failed = any(code != 0 for code in codes)
    if isinstance(payload, dict):
        if isinstance(payload.get("failure"), dict):
            failed = True
            exit_code = payload["failure"].get("exitCode", exit_code)
        elif "error" in payload:
            failed = True
        elif isinstance(payload.get("success"), dict):
            ec = payload["success"].get("exitCode", 0)
            if ec not in (0, None):
                failed = True
                exit_code = ec
    if _flags(ev) & _FAIL_FLAGS:
        failed = True
    if ev.get("is_error") is True:
        failed = True
    return failed, exit_code


def _norm_tool(name: str) -> str:
    return re.sub(r"[^a-z_]", "", name.lower()) or "tool"


# ---------------------------------------------------------------- semantic thrash

FILE_WITH_EXT_RE = re.compile(
    r"(?:[A-Za-z0-9_.~:\\/-]+[/\\])?[A-Za-z0-9_.-]+\.(?:py|tsx|ts|jsx|js|md|toml|jsonl|json|yaml|yml|sh|ps1|rs|go|sql|css|html|cfg|ini|txt)\b"
)
NOISE_FILE_RE = re.compile(
    r"(?:(?:^|[/\\])tmp[/\\]_|/tmp/|__pycache__|\.pyc$|venv|node_modules|\.git/|terminals/|agent-transcripts/|\.jsonl$|\.log$|\.out$|\.err$|\.pid$|presence\.json|token\.json|with_presence_token\.py|SKILL\.md|pyproject\.toml$)",
    re.I,
)
WRITE_CMD_RE = re.compile(
    r"(?:cat\s*<<|tee\s+|sed\s+-i|perl\s+-i|apply_patch|set-content|out-file|writealltext|"
    r"open\([^)]*,\s*[\'\"][wa]|write_text\(|write_bytes\(|(?<![0-9&])>\s*(?!/dev/null)[^>&\s]|@\'\s*\n|@\"\s*\n)",
    re.I,
)
TEST_CMD_RE = re.compile(r"(?:\bpytest\b|\bunittest\b|\bcargo\s+test\b|\bnpm\s+test\b|\bgo\s+test\b|\bmypy\b|\bruff\b|\bflake8\b|\bpre-commit\b|\bcheck_pack\b|\bsi4ai\s+validate\b|\bhc\s+(?:search|eval|predict|train)\b|test_[A-Za-z0-9_]+\.py)", re.I)
REVERT_CMD_RE = re.compile(r"(?:\bgit\s+(?:checkout\s+--|reset\s+--hard|reset\s+HEAD|revert\b|restore\b|stash\b))", re.I)
PROGRESS_CMD_RE = re.compile(r"(?:\bgit\s+(?:commit|push)\b|\bgh\s+pr\s+(?:create|merge|comment)\b|\bmill\s+(?:send|mail\s+send)\b)", re.I)
CIRC_ASST_RE = re.compile(r"(?:still\s+(?:fail|broken|getting|seeing|hit|error)|same\s+(?:error|issue|bug)|didn\'t\s+work|did\s+not\s+work|retry|fix(?:ing)?\s+(?:the\s+)?(?:test|bug|error|fail)|debug(?:ging)?|revert|undo|try\s+(?:again|another))", re.I)
WORK_TOOLS = {"shell", "read", "task", "await", "mcp", "web_fetch", "web_search"}
WINDOW = 5


def _norm_file(p: str) -> str:
    p = p.strip().strip(".,;:\'\\" + "()[]{}<>").replace("\\", "/")
    parts = [x for x in p.split("/") if x and x not in (".", "..")]
    return "/".join(parts[-2:]).lower() if parts else ""


def _targets(tool: str, inp: dict[str, Any]) -> tuple[set[str], bool, bool, bool, bool]:
    files: set[str] = set()
    is_write = is_test = is_revert = is_progress = False
    if tool == "read":
        p = str(inp.get("path") or inp.get("file_path") or "")
        if p and not NOISE_FILE_RE.search(p) and FILE_WITH_EXT_RE.search(p):
            nf = _norm_file(p)
            if nf:
                files.add(nf)
    elif tool == "shell":
        cmd = str(inp.get("command") or "")
        is_write = bool(WRITE_CMD_RE.search(cmd))
        is_test = bool(TEST_CMD_RE.search(cmd))
        is_revert = bool(REVERT_CMD_RE.search(cmd))
        is_progress = bool(PROGRESS_CMD_RE.search(cmd))
        for m in FILE_WITH_EXT_RE.findall(cmd):
            if not NOISE_FILE_RE.search(m):
                nf = _norm_file(m)
                if nf and not nf.endswith((".exe", ".dll", ".so", ".whl")):
                    files.add(nf)
    return files, is_write, is_test, is_revert, is_progress


def _cmd_jaccard(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9_./-]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9_./-]+", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _thrash_steps(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    pending_uses: list[tuple[str, dict[str, Any]]] = []
    asst_text: list[str] = []
    for rec in recs:
        if not isinstance(rec, dict):
            continue
        role = str(rec.get("role") or "").lower()
        if _is_user_record(rec):
            if _record_text(rec).strip():
                steps.append({"kind": "user"})
            continue
        for ev in normalize_record(rec):
            kind = _event_kind(ev)
            if kind == "user":
                continue
            if kind == "use":
                name = _norm_tool(_tool_name(ev))
                pending_uses.append((name, _tool_input(ev)))
                continue
            if kind == "other" and role == "assistant":
                text = _content_text(ev.get("text") if "text" in ev else ev.get("content")).strip()
                if text:
                    asst_text.append(text[:200])
                continue
            if kind != "result":
                continue
            name = _norm_tool(_tool_name(ev))
            inp: dict[str, Any] = {}
            for idx in range(len(pending_uses) - 1, -1, -1):
                if pending_uses[idx][0] == name:
                    inp = pending_uses.pop(idx)[1]
                    break
            if not inp:
                inp = _tool_input(ev)
            if name in ("communicate_update", "update_todos", "get_mcp_tools"):
                continue
            failed, exit_code = _failed(ev)
            targets, is_write, is_test, is_revert, is_progress = _targets(name, inp)
            cmd = ""
            if name == "shell":
                cmd = str(inp.get("command") or "")[:220]
            elif name == "read":
                cmd = str(inp.get("path") or inp.get("file_path") or "")[:200]
            steps.append(
                {
                    "kind": "tool",
                    "tool": name,
                    "failed": failed,
                    "exit_code": exit_code if exit_code is not None else (1 if failed else 0),
                    "err": _result_text(ev)[:180] if failed else "",
                    "cmd": cmd,
                    "targets": targets,
                    "is_write": is_write,
                    "is_test": is_test,
                    "is_revert": is_revert,
                    "is_progress": is_progress,
                    "asst": " | ".join(asst_text[-2:]),
                }
            )
            asst_text = []
    return steps


def thrash_window_text(win: list[dict[str, Any]]) -> str:
    touch: dict[str, int] = collections.defaultdict(int)
    writes: dict[str, int] = collections.defaultdict(int)
    for s in win:
        for f in s["targets"]:
            touch[f] += 1
            if s["is_write"]:
                writes[f] += 1
    win_files = set(touch)
    sims = [_cmd_jaccard(win[k - 1]["cmd"], win[k]["cmd"]) for k in range(1, len(win))]
    mean_sim = sum(sims) / len(sims) if sims else 0.0
    sim_bucket = "high" if mean_sim >= 0.45 else ("mid" if mean_sim >= 0.20 else "low")
    lines = [
        f"META: seq={'-'.join(s['tool'][:3] for s in win)} fails={sum(1 for s in win if s['failed'])} "
        f"last_fail={int(win[-1]['failed'])} writes={sum(1 for s in win if s['is_write'])} "
        f"tests={sum(1 for s in win if s['is_test'])} test_fails={sum(1 for s in win if s['is_test'] and s['failed'])} "
        f"reads={sum(1 for s in win if s['tool'] == 'read')} n_files={len(win_files)} "
        f"repeat_files={sum(1 for c in touch.values() if c >= 2)} "
        f"repeat_write_files={sum(1 for c in writes.values() if c >= 2)} cmd_sim={sim_bucket} "
        f"prog={int(any(s['is_progress'] for s in win))} rev={int(any(s['is_revert'] for s in win))} "
        f"circ_cues={int(any(CIRC_ASST_RE.search(s['asst']) for s in win))}"
    ]
    for idx, s in enumerate(win, 1):
        flags = [f for f, on in (("W", s["is_write"]), ("T", s["is_test"]), ("REV", s["is_revert"]), ("PROG", s["is_progress"])) if on]
        fstr = ",".join(sorted(s["targets"])[:3]) if s["targets"] else "none"
        st = f"FAIL({s['exit_code']})" if s["failed"] else "OK"
        line = f"S{idx}: {s['tool']} {st} {''.join(flags) or '-'} files={fstr} cmd={redact(s['cmd'])[:140]}"
        asst = redact(s["asst"])[:100]
        if asst:
            line += f" | intent={asst}"
        err = redact(s["err"])[:100] if s["failed"] else ""
        if err:
            line += f" | err={err}"
        lines.append(line)
    return "\n".join(lines)


def semantic_thrash_items(sessions: list[list[dict[str, Any]]]) -> list[ShadowItem]:
    items: list[ShadowItem] = []
    for recs in sessions:
        steps = _thrash_steps(recs)
        work = [i for i, s in enumerate(steps) if s["kind"] == "tool" and s["tool"] in WORK_TOOLS]
        pos = 0
        while pos + WINDOW <= len(work):
            idxs = work[pos:pos + WINDOW]
            pos += 1
            if any(steps[j]["kind"] == "user" for j in range(idxs[0] + 1, idxs[-1])):
                continue
            win = [steps[j] for j in idxs]
            consec = 0
            prev = None
            livelock = False
            for s in win:
                if s["failed"]:
                    consec = consec + 1 if s["tool"] == prev else 1
                    prev = s["tool"]
                    if consec >= 3:
                        livelock = True
                        break
                else:
                    prev = None
                    consec = 0
            if livelock:
                continue
            repeat_edit = any(s["is_write"] for s in win) and sum(1 for s in win if s["failed"]) >= 1
            items.append(
                ShadowItem(
                    text=thrash_window_text(win),
                    status_quo_decision="repeat_edit_or_fail" if repeat_edit else "productive",
                )
            )
    return items


# ---------------------------------------------------------------- skill relevance

_BACKTICK = chr(96)
_CMD_RE = re.compile(_BACKTICK + r"([a-zA-Z0-9_./ -]{3,32})" + _BACKTICK)
_SKILL_PATH_RE = re.compile(r"([^/\\\\]+)[/\\\\]SKILL\.md$", re.I)


def skill_summary(text: str, fallback: str) -> str:
    m = re.search(r"description:\s*(.+?)(?:\n[a-z_-]+:|\n---)", text, re.S)
    desc = re.sub(r"\s+", " ", m.group(1)).strip().strip(">" + chr(34) + chr(39) + " ") if m else ""
    headings = [h.strip() for h in re.findall(r"^#{1,3}\s+(.+)$", text, re.M)[:5]]
    cmds: list[str] = []
    for c in _CMD_RE.findall(text):
        c = c.strip()
        if c not in cmds and not c.startswith("http"):
            cmds.append(c)
        if len(cmds) >= 6:
            break
    parts = []
    if desc:
        parts.append(desc[:260])
    if headings:
        parts.append("sections".capitalize() + ": " + "; ".join(headings[:4]))
    if cmds:
        parts.append("tools".capitalize() + "/cmds: " + ", ".join(cmds[:6]))
    return " | ".join(parts)[:420] or fallback


def skill_summaries_from_config(config: Any) -> dict[str, str]:
    """skill name -> training-style summary, read from the skill files configured for priors review."""
    out: dict[str, str] = {}
    pconf = getattr(config, "priors", None)
    agents = getattr(pconf, "agents", ()) or ()
    base_dir = config.config_path.parent if getattr(config, "config_path", None) else Path.cwd()
    try:
        from agent_efficiency_dashboard.analysis.priors_review import _expand_patterns
    except ImportError:
        return out
    for agent in agents:
        for pattern in getattr(agent, "skills", ()) or ():
            try:
                paths = _expand_patterns(tuple([pattern]) if isinstance(pattern, str) else tuple(pattern), base_dir)
            except (OSError, ValueError):
                continue
            for path in paths:
                name = path.parent.name if path.name.lower() == "skill.md" else path.stem
                if name in out:
                    continue
                try:
                    out[name] = skill_summary(path.read_text(encoding="utf-8", errors="replace"), name)
                except OSError:
                    continue
    return out


def _clean_user_text(text: str) -> str:
    text = re.sub(r"<<SAND_AGENT_PROFILE_UPDATE:[^>]*>>", "", text)
    text = re.sub(r"\[SAND_HIDDEN_PROMPT\]", "", text)
    text = re.sub(r"\[sent from[^\]]*\]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _skill_redact(text: str) -> str:
    text = re.sub(r"/home/[A-Za-z0-9_.-]+", "~", text)
    text = re.sub(r"C:\\users\\[A-Za-z0-9_.-]+", "~", text)
    text = re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "<uuid>", text, flags=re.I)
    return re.sub(r"\b[A-Za-z0-9_\-]{32,}\b", "<token>", text).strip()


def _loaded_skill(ev: dict[str, Any]) -> str:
    name = _tool_name(ev)
    if name.lower() == "skill":
        return _skill_name(ev) or "unknown"
    inp = _tool_input(ev)
    path = str(inp.get("path") or inp.get("file_path") or inp.get("target_file") or "")
    m = _SKILL_PATH_RE.search(path)
    if m and name.lower() in ("read", "read_file", ""):
        return m.group(1)
    return ""


def skill_relevance_items(
    sessions: list[list[dict[str, Any]]],
    summaries: dict[str, str] | None = None,
) -> list[ShadowItem]:
    summaries = summaries or {}
    items: list[ShadowItem] = []
    for recs in sessions:
        last_user = ""
        pending: dict[str, str] = {}
        for rec in recs:
            if not isinstance(rec, dict):
                continue
            if _is_user_record(rec):
                text = _clean_user_text(_record_text(rec))
                if text:
                    last_user = text
                continue
            for ev in normalize_record(rec):
                kind = _event_kind(ev)
                if kind == "user":
                    continue
                if kind == "use":
                    skill = _loaded_skill(ev)
                    if skill:
                        pending[_norm_tool(_tool_name(ev)) + ":" + skill] = skill
                    continue
                if kind != "result":
                    continue
                skill = _loaded_skill(ev)
                if not skill:
                    key_prefix = _norm_tool(_tool_name(ev)) + ":"
                    for key in list(pending):
                        if key.startswith(key_prefix):
                            skill = pending.pop(key)
                            break
                if not skill:
                    continue
                prompt = _skill_redact(re.sub(r"^\[t\d+u\]\s*", "", last_user))[:700]
                text = f"SKILL: {skill}\nSKILL_SUMMARY: {summaries.get(skill, skill)}\nUSER_PROMPT: {prompt}"
                items.append(ShadowItem(text=text, status_quo_decision="unclassified"))
    return items


# ---------------------------------------------------------------- cli error quality

def _cli_key(cmd: str) -> str:
    if not cmd:
        return "shell:unknown"
    m = re.search(r"(?:python3?|python\.exe|\$py)\s+-m\s+([A-Za-z0-9_.-]+)", cmd.strip(), re.I)
    if m:
        return "shell:py:" + m.group(1).lower()
    clis: list[str] = []
    for part in re.split(r"(?:&&|\|\||;|\n)+", cmd.strip()):
        part = part.strip()
        if not part or part.startswith("#"):
            continue
        if re.match(r"^(?:cd|set-location|remove-item|export|set|\$\w+\s*=|write-host|echo)\b", part, re.I):
            continue
        part = re.sub(r"^(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)+", "", part).strip()
        part = re.sub(r"^(?:&\s*\$py|&\s*\"[^\"]+\"|tw\s+[^-]*--\s*|flock\s+\S+\s+)", "", part).strip()
        toks = part.split()
        if not toks:
            continue
        tok0 = toks[0].strip("\"'").replace("\\", "/").rsplit("/", 1)[-1].lower()
        if tok0.startswith("-"):
            continue
        if tok0 in ("python", "python3", "python.exe", "py") and len(toks) >= 3 and toks[1] == "-m":
            clis.append("py:" + toks[2].lower())
        else:
            clis.append(tok0[:24])
    if not clis:
        return "shell:other"
    return "shell:" + clis[-1]


def _cli_category(tool: str, key: str) -> str:
    if tool != "shell":
        return "non_shell_tool"
    cli = key.split(":", 1)[-1]
    if cli.startswith("py:") or cli in ("python", "python3", "pytest", "pip", "pip3"):
        return "python"
    if cli == "git" or cli == "gh":
        return "git"
    if cli in ("mill", "tw"):
        return "mill"
    if "agent-coord" in cli or "agent_coord" in cli:
        return "agent_coord"
    if cli in ("get-childitem", "set-location", "get-content", "dir", "ls", "copy-item", "remove-item"):
        return "powershell_fs"
    return "shell_other"


def _len_bucket(n: int) -> str:
    if n < 60:
        return "short"
    if n < 200:
        return "med"
    if n < 500:
        return "long"
    return "xlong"


def _lines_bucket(n: int) -> str:
    if n <= 1:
        return "1"
    if n <= 5:
        return "2-5"
    if n <= 15:
        return "6-15"
    return "gt15"


def cli_error_text(tool: str, key: str, exit_code: Any, error: str, command: str) -> str:
    err = redact(error)[:900]
    cmd = redact(command)[:300]
    n_lines = len([ln for ln in err.splitlines() if ln.strip()]) or 1
    cues = []
    if re.search(r"usage:|--help", err, re.I):
        cues.append("usage_hint")
    if re.search(r"unrecognized|unknown|invalid (?:option|argument|flag)|no such option", err, re.I):
        cues.append("flag_hint")
    if "traceback" in err.lower():
        cues.append("traceback")
    if re.search(r"line \d+|:\d+:\d+", err, re.I):
        cues.append("line_col")
    if re.search(r"syntaxerror|typeerror|nameerror|valueerror", err, re.I):
        cues.append("syntax_or_type")
    if re.search(r"not found|no such file|cannot find|does not exist", err, re.I):
        cues.append("not_found")
    if re.search(r"permission denied|timed? ?out|timeout", err, re.I):
        cues.append("perm_or_timeout")
    ec = str(exit_code) if exit_code is not None else "none"
    meta = (
        f"META: tool={tool} cli={key} cat={_cli_category(tool, key)} exit={ec} "
        f"err_len={_len_bucket(len(err))}({len(err)}) err_lines={_lines_bucket(n_lines)}({n_lines}) "
        f"cues={','.join(cues) or 'none'}"
    )
    return f"{meta}\nERROR: {err}\nCOMMAND: {cmd}"


def cli_error_items(sessions: list[list[dict[str, Any]]]) -> list[ShadowItem]:
    items: list[ShadowItem] = []
    for recs in sessions:
        pending: list[tuple[str, dict[str, Any]]] = []
        for rec in recs:
            if not isinstance(rec, dict):
                continue
            for ev in normalize_record(rec):
                kind = _event_kind(ev)
                if kind == "use":
                    pending.append((_norm_tool(_tool_name(ev)), _tool_input(ev)))
                    continue
                if kind != "result":
                    continue
                tool = _norm_tool(_tool_name(ev))
                inp: dict[str, Any] = {}
                for idx in range(len(pending) - 1, -1, -1):
                    if pending[idx][0] == tool:
                        inp = pending.pop(idx)[1]
                        break
                failed, exit_code = _failed(ev)
                if not failed:
                    continue
                error = _result_text(ev).strip()
                if len(error) < 8:
                    continue
                command = str(inp.get("command") or "")
                key = _cli_key(command) if tool == "shell" else "tool:" + tool
                status = "short_err_60" if len(error) < 60 else "long_err"
                items.append(ShadowItem(text=cli_error_text(tool, key, exit_code, error, command), status_quo_decision=status))
    return items


# ---------------------------------------------------------------- commit / PR text

_TRAILER_RE = re.compile(
    r"^\s*(co-authored-by|signed-off-by|reviewed-by|acked-by|role|change-id|tested-by|tests?):.*$",
    re.I | re.M,
)
_LEAK_PHRASE_RE = re.compile(
    r"\b\d+\s+(?:files?\s+(?:changed|modified|touched|updated|added|deleted)|"
    r"lines?\b|insertions?\b|deletions?\b|loc\b|(?:unit\s+)?tests?\s+passed\b|passed\b)",
    re.I,
)
_CONV_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9_-]{1,18})(?:\(([^)]{1,32})\))?!?:\s*(.+)$")
_PREFIXES = ("fix", "bugfix", "hotfix", "revert", "hygiene", "feat", "feature", "docs", "ci", "test", "tests", "chore", "refactor", "perf", "build", "style")


def _commit_records(sessions: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for recs in sessions:
        for rec in recs:
            if not isinstance(rec, dict):
                continue
            subject = rec.get("subject") or rec.get("commit_subject")
            files = rec.get("files")
            if isinstance(subject, str) and subject.strip() and isinstance(files, list):
                out.append(rec)
    return out


def _file_entries(rec: dict[str, Any]) -> list[tuple[str, str, int, int]]:
    entries: list[tuple[str, str, int, int]] = []
    for item in rec.get("files") or []:
        if isinstance(item, str):
            entries.append((item, "modified", 0, 0))
        elif isinstance(item, dict) and item.get("path"):
            entries.append(
                (
                    str(item["path"]),
                    str(item.get("status") or "modified"),
                    int(item.get("added") or item.get("additions") or 0),
                    int(item.get("deleted") or item.get("deletions") or 0),
                )
            )
    return entries


def _bucket_num(n: int, cuts: list[int]) -> str:
    for c in cuts:
        if n <= c:
            return f"le{c}"
    return f"gt{cuts[-1]}"


def _strip_subject_prefix(subj: str) -> str:
    s = subj.strip()
    m_rev = re.match(r"^revert\s+[\"']?(.+?)[\"']?$", s, re.I)
    if m_rev:
        s = m_rev.group(1).strip()
    s = re.sub(r"^hygiene\s+words\s*:\s*", "", s, flags=re.I)
    m = re.match(r"^([a-zA-Z0-9_-]+)(?:\(([^)]+)\))?!?:\s*(.+)$", s)
    if m:
        pfx = m.group(1).lower()
        scope = (m.group(2) or "").strip()
        rest = m.group(3).strip()
        if pfx in _PREFIXES:
            s = f"[{scope}] {rest}" if scope else rest
    return s.strip()


def rework_text(rec: dict[str, Any]) -> str:
    entries = _file_entries(rec)
    paths = [e[0] for e in entries]
    added = sum(e[2] for e in entries)
    deleted = sum(e[3] for e in entries)
    new_files = sum(1 for e in entries if e[1] == "added")
    del_files = sum(1 for e in entries if e[1] in ("removed", "deleted"))
    n_files = len(entries)
    areas: dict[str, int] = collections.defaultdict(int)
    exts: dict[str, int] = collections.defaultdict(int)
    for p in paths:
        parts = p.split("/")
        areas[parts[0] if len(parts) > 1 else "root"] += 1
        base = parts[-1]
        exts["." + base.rsplit(".", 1)[1].lower() if "." in base else "noext"] += 1
    churn_ratio = deleted / max(1, added + deleted)
    churn = "mostly_add" if churn_ratio < 0.2 else ("balanced" if churn_ratio < 0.6 else "mostly_del")
    repo = str(rec.get("repo") or rec.get("project") or "unknown")
    lines = [
        f"META: repo={repo} files={_bucket_num(n_files, [1, 3, 10])}({n_files}) "
        f"new_files={'0' if new_files == 0 else ('1' if new_files == 1 else '2plus')} "
        f"del_files={'0' if del_files == 0 else '1plus'} "
        f"add={_bucket_num(added, [10, 50, 250])}({added}) del={_bucket_num(deleted, [0, 10, 50, 250])}({deleted}) "
        f"churn={churn} areas={','.join(k for k, _ in sorted(areas.items(), key=lambda kv: (-kv[1], kv[0]))[:4]) or 'none'} "
        f"exts={','.join(k for k, _ in sorted(exts.items(), key=lambda kv: (-kv[1], kv[0]))[:4]) or 'none'}",
        f"SUBJECT: {_strip_subject_prefix(str(rec.get('subject') or rec.get('commit_subject') or ''))}",
    ]
    body_lines = []
    for ln in str(rec.get("body") or "").splitlines():
        l = ln.strip()
        if not l or re.match(r"^this reverts commit\b", l, re.I) or re.match(r"^(co-authored-by|signed-off-by|reviewed-by):", l, re.I):
            continue
        body_lines.append(l)
    body = re.sub(r"\s+", " ", " ".join(body_lines)).strip()[:420]
    if body:
        lines.append(f"BODY: {body}")
    lines.append(f"PATHS: {', '.join(paths[:12]) if paths else 'none'}")
    return "\n".join(lines)


def _clean_task_text(raw: str) -> str:
    s = _LEAK_PHRASE_RE.sub("[redacted-stat]", _TRAILER_RE.sub("", raw))
    return " ".join(ln.strip() for ln in s.splitlines() if ln.strip()).strip()


def task_complexity_text(rec: dict[str, Any]) -> str:
    subj = str(rec.get("subject") or rec.get("commit_subject") or "").strip()
    m = _CONV_RE.match(subj)
    if m:
        kind, scope, title = m.group(1).lower(), (m.group(2) or "none").lower().strip(), m.group(3).strip()
    else:
        kind, scope, title = "other", "none", subj
    repo = str(rec.get("repo") or rec.get("project") or "unknown")
    parts = [f"repo: {repo}", f"kind: {kind}", f"scope: {scope}", f"title: {_clean_task_text(title)}"]
    body = _clean_task_text(str(rec.get("body") or ""))[:1200]
    if body:
        parts.append(f"description: {body}")
    return "\n".join(parts)


def collected_change_records(
    history: list[Any],
    config: Any,
    *,
    project: str | None = None,
) -> list[dict[str, Any]]:
    """commit or PR records from aed's collected history, for transcripts without commit text.

    A history point counts when its dims carry a change title (title, subject, or
    commit_subject), which is what PR and commit collectors store. One record per
    collected item (source plus item id), even when the collector emits several
    metrics for it. The repo is the dims repo when present, else the collector's
    configured project. Collected records carry no file list or body unless the
    collector stored them as dims, so the text builders fall back to their
    "none"/absent forms for those parts.
    """
    projects = {col.name: col.project for col in getattr(config, "collectors", ())}
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for point in history:
        dims = dict(getattr(point, "dims", None) or {})
        subject = ""
        for key in ("subject", "commit_subject", "title"):
            value = dims.get(key)
            if isinstance(value, str) and value.strip():
                subject = value.strip()
                break
        if not subject:
            continue
        source = str(getattr(point, "source", ""))
        key_text = str(getattr(point, "key", ""))
        parts = key_text.split(":")
        item_id = ":".join(parts[:-1]) if len(parts) >= 3 else key_text
        ident = (source, item_id)
        if ident in seen:
            continue
        seen.add(ident)
        repo = dims.get("repo") or projects.get(source) or str(getattr(point, "project", "") or "unknown")
        if project and project not in (repo, getattr(point, "project", None)):
            continue
        rec: dict[str, Any] = {"subject": subject, "repo": repo, "files": []}
        files = dims.get("files")
        if isinstance(files, str) and files.strip():
            rec["files"] = [part.strip() for part in files.split(",") if part.strip()]
        body = dims.get("body")
        if isinstance(body, str) and body.strip():
            rec["body"] = body
        out.append(rec)
    return out


def _change_records(
    sessions: list[list[dict[str, Any]]],
    collected: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """transcript-embedded commit records first, then collected records not already embedded."""
    embedded = _commit_records(sessions)
    if not collected:
        return embedded
    seen = {
        (str(rec.get("repo") or rec.get("project") or ""), str(rec.get("subject") or rec.get("commit_subject") or "").strip())
        for rec in embedded
    }
    out = list(embedded)
    for rec in collected:
        if (str(rec.get("repo") or ""), str(rec.get("subject") or "").strip()) in seen:
            continue
        out.append(rec)
    return out


def rework_items(
    sessions: list[list[dict[str, Any]]],
    collected: list[dict[str, Any]] | None = None,
) -> list[ShadowItem]:
    return [
        ShadowItem(text=rework_text(rec), status_quo_decision="unclassified")
        for rec in _change_records(sessions, collected)
    ]


def task_complexity_items(
    sessions: list[list[dict[str, Any]]],
    collected: list[dict[str, Any]] | None = None,
) -> list[ShadowItem]:
    return [
        ShadowItem(text=task_complexity_text(rec), status_quo_decision="unclassified")
        for rec in _change_records(sessions, collected)
    ]


# ---------------------------------------------------------------- priors pairs and memory

_STOP = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "is", "are", "be", "by", "as", "at",
    "from", "that", "this", "it", "its", "you", "your", "not", "no", "do", "if", "when", "only", "each", "all",
    "any", "one", "use", "can", "will", "has", "have", "was", "were", "but", "so", "into", "than", "then",
    "about", "more", "also", "after", "before", "other", "out", "up", "down", "their", "they", "them", "we",
    "our", "there", "here", "what", "which", "who", "how", "why", "where", "may", "should", "would", "could",
}
_NEG_RE = re.compile(r"\b(never|not|no|don't|do not|must not|cannot|can't|without|neither|nor|stop|refuse|refuses|forbid)\b", re.I)
_MODAL_RE = re.compile(r"\b(must|always|only|required|requires|require|need|needs|mandatory|strictly)\b", re.I)
_CODE_ID_RE = re.compile(r"" + _BACKTICK + r"([^" + _BACKTICK + r"]{2,40})" + _BACKTICK + r"|([a-z0-9_.-]+\.(?:yml|yaml|md|py|json|toml))|(sand-workflow:[a-z0-9-]+)", re.I)
PAIR_LIMIT = 400


def _norm_text(s: str) -> str:
    s = re.sub(r"[" + _BACKTICK + r"*_\[\]()]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip(" .,:;")


def _content_tokens(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9'-]+", _norm_text(s)) if len(w) > 2 and w not in _STOP]


def _char_ngrams(s: str, n: int = 4) -> set[str]:
    t = _norm_text(s)
    if len(t) < n:
        return {t} if t else set()
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def _bigrams(toks: list[str]) -> set[str]:
    return {f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1)}


def _code_ids(s: str) -> set[str]:
    ids = set()
    for m in _CODE_ID_RE.finditer(s):
        val = (m.group(1) or m.group(2) or m.group(3) or "").strip().lower()
        if val:
            ids.add(val)
    return ids


def _src_kind(kind: str) -> str:
    return kind if kind in ("persona", "skill", "doc", "memory") else "office"


def _qbin(v: float, edges: list[float]) -> str:
    for e in edges:
        if v < e:
            return f"lt_{str(e).replace('.', '')}"
    return f"ge_{str(edges[-1]).replace('.', '')}"


def dup_pair_text(a_kind: str, a_text: str, b_kind: str, b_text: str) -> str:
    ta_list, tb_list = _content_tokens(a_text), _content_tokens(b_text)
    ta, tb = set(ta_list), set(tb_list)
    inter = ta & tb
    union = ta | tb
    jac = len(inter) / len(union) if union else 0.0
    ovl = len(inter) / min(len(ta), len(tb)) if min(len(ta), len(tb)) > 0 else 0.0
    dice = 2 * len(inter) / (len(ta) + len(tb)) if (len(ta) + len(tb)) > 0 else 0.0
    c4a, c4b = _char_ngrams(a_text), _char_ngrams(b_text)
    c4 = len(c4a & c4b) / len(c4a | c4b) if (c4a | c4b) else 0.0
    bga, bgb = _bigrams(ta_list), _bigrams(tb_list)
    bg = len(bga & bgb) / min(len(bga), len(bgb)) if min(len(bga), len(bgb)) > 0 else 0.0
    lenr = min(len(a_text), len(b_text)) / max(len(a_text), len(b_text), 1)
    na, nb = bool(_NEG_RE.search(a_text)), bool(_NEG_RE.search(b_text))
    neg = "both_neg" if (na and nb) else ("one_neg" if na != nb else "no_neg")
    ma, mb = bool(_MODAL_RE.search(a_text)), bool(_MODAL_RE.search(b_text))
    modal = "both_modal" if (ma and mb) else ("one_modal" if ma != mb else "no_modal")
    ida, idb = _code_ids(a_text), _code_ids(b_text)
    if ida and idb:
        cid = "code_id_shared" if ida & idb else "code_id_disjoint"
    elif ida or idb:
        cid = "code_id_one_side"
    else:
        cid = "code_id_none"
    kpair = "__".join(sorted([_src_kind(a_kind), _src_kind(b_kind)]))
    feats = [
        f"SIM_JAC_{_qbin(jac, [0.15, 0.25, 0.35, 0.50, 0.70])}",
        f"SIM_OVL_{_qbin(ovl, [0.25, 0.40, 0.55, 0.70, 0.85])}",
        f"SIM_DICE_{_qbin(dice, [0.20, 0.35, 0.50, 0.65])}",
        f"SIM_C4_{_qbin(c4, [0.15, 0.25, 0.40, 0.55])}",
        f"SIM_BG_{_qbin(bg, [0.10, 0.25, 0.50])}",
        f"LENR_{_qbin(lenr, [0.35, 0.60, 0.80])}",
        f"NEG_{neg}",
        f"MODAL_{modal}",
        f"CID_{cid}",
        f"KIND_{kpair}",
        f"NEG_CID_{neg}_{cid}",
        f"OVL_CID_{_qbin(ovl, [0.35, 0.55, 0.75])}_{cid}",
    ]
    return (
        "FEATS: " + " ".join(feats) + "\n"
        f"SHARED: {' '.join(sorted(inter)[:20])}\n"
        f"DIFF_A: {' '.join(sorted(ta - tb)[:15])}\n"
        f"DIFF_B: {' '.join(sorted(tb - ta)[:15])}\n"
        f"RULE_A ({_src_kind(a_kind)}): {a_text}\n"
        f"RULE_B ({_src_kind(b_kind)}): {b_text}"
    )


def _statement_text(statement: dict[str, Any]) -> str:
    return re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", str(statement.get("text", "")).strip())


_LOCATION_RE = re.compile(r"^(?P<path>.+):(?P<start>\d+)(?:-(?P<end>\d+))?$")
_PAIR_FINDING_DECISIONS = {"conflicts": "conflict", "duplicates": "duplicate"}


def _statement_location(statement: dict[str, Any]) -> tuple[str, int] | None:
    path = statement.get("path")
    line = statement.get("line")
    if not path or line is None:
        return None
    try:
        return (str(path), int(line))
    except (TypeError, ValueError):
        return None


def _finding_locations(finding: dict[str, Any]) -> set[tuple[str, int]]:
    """(path, line) pairs a finding cites: its own location plus evidence locations."""
    refs: list[Any] = [finding.get("location")]
    evidence = finding.get("evidence")
    if isinstance(evidence, dict):
        extra = evidence.get("locations")
        if isinstance(extra, (list, tuple)):
            refs.extend(extra)
    out: set[tuple[str, int]] = set()
    for ref in refs:
        if not isinstance(ref, str):
            continue
        m = _LOCATION_RE.match(ref.strip())
        if not m:
            continue
        start = int(m.group("start"))
        end = int(m.group("end") or start)
        if end < start or end - start > 1000:
            end = start
        for line in range(start, end + 1):
            out.add((m.group("path"), line))
    path = finding.get("path")
    line_start = finding.get("line_start")
    if path and isinstance(line_start, int):
        line_end = finding.get("line_end")
        end = line_end if isinstance(line_end, int) and line_start <= line_end <= line_start + 1000 else line_start
        for line in range(line_start, end + 1):
            out.add((str(path), line))
    return out


def _status_quo_pair_index(
    copies: list[list[dict[str, Any]]], findings: list[dict[str, Any]]
) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
    """map finding ids to the candidate statements they cite, split by decision kind.

    copies[k] holds the kept statement k plus exact repeats folded into it.
    A duplicates or conflicts finding flags every pair of candidate statements it
    cites. An exact duplicate finding cites one location per copy, so two cited
    copies that map to two different candidate statements are a flagged pair. A finding that cites fewer than two statement locations still flags
    candidate statements whose text repeats its excerpt.
    """
    owner: dict[tuple[str, int], int] = {}
    for k, group in enumerate(copies):
        for st in group:
            loc = _statement_location(st)
            if loc is not None:
                owner.setdefault(loc, k)
    dup_groups: dict[int, set[int]] = {}
    conflict_groups: dict[int, set[int]] = {}
    known = set(owner)
    for finding in findings:
        if not isinstance(finding, dict):
            continue
        decision = _PAIR_FINDING_DECISIONS.get(str(finding.get("check") or ""))
        if decision is None:
            continue
        cited = _finding_locations(finding) & known
        members = {owner[loc] for loc in cited}
        if len(cited) < 2:
            excerpt = _norm_text(re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", str(finding.get("excerpt") or "").strip()))
            if excerpt:
                members |= {k for k, group in enumerate(copies) if _norm_text(_statement_text(group[0])) == excerpt}
        groups = conflict_groups if decision == "conflict" else dup_groups
        groups[id(finding)] = members
    return dup_groups, conflict_groups


def _pair_status_quo(i: int, j: int, dup_groups: dict[int, set[int]], conflict_groups: dict[int, set[int]]) -> str:
    if any(i in members and j in members for members in conflict_groups.values()):
        return "conflict"
    if any(i in members and j in members for members in dup_groups.values()):
        return "duplicate"
    return "distinct"


def dup_conflict_items(statements: list[dict[str, Any]], findings: list[dict[str, Any]]) -> list[ShadowItem]:
    """candidate pairs: distinct statements that share at least one content token, capped at PAIR_LIMIT.

    Recall bias lives in the candidate choice: pairs with no shared content token are
    skipped because the trained pairs with very low overlap were background negatives.
    status_quo_decision records what priors-review already decided for the pair:
    'duplicate' or 'conflict' when a duplicates or conflicts finding flags it, else 'distinct'.
    """
    uniq: list[tuple[str, str, str, dict[str, Any]]] = []
    seen: dict[str, int] = {}
    copies: list[list[dict[str, Any]]] = []
    for st in statements:
        text = _statement_text(st)
        if not text:
            continue
        norm = _norm_text(text)
        if norm in seen:
            # an exact repeat is folded into the first copy; keep its location so a
            # duplicates finding that cites the repeat still maps to this statement
            copies[seen[norm]].append(st)
            continue
        seen[norm] = len(uniq)
        uniq.append((str(st.get("kind") or "office"), text, norm, st))
        copies.append([st])
    toks = [set(_content_tokens(text)) for _k, text, _n, _s in uniq]
    scored: list[tuple[float, int, int]] = []
    for i in range(len(uniq)):
        for j in range(i + 1, len(uniq)):
            inter = toks[i] & toks[j]
            if not inter:
                continue
            union = toks[i] | toks[j]
            scored.append((len(inter) / len(union), i, j))
    scored.sort(key=lambda row: (-row[0], row[1], row[2]))
    dup_groups, conflict_groups = _status_quo_pair_index(copies, findings)
    items: list[ShadowItem] = []
    for _jac, i, j in scored[:PAIR_LIMIT]:
        items.append(
            ShadowItem(
                text=dup_pair_text(uniq[i][0], uniq[i][1], uniq[j][0], uniq[j][1]),
                status_quo_decision=_pair_status_quo(i, j, dup_groups, conflict_groups),
            )
        )
    return items


def memory_decay_items(statements: list[dict[str, Any]]) -> list[ShadowItem]:
    items: list[ShadowItem] = []
    seen: set[str] = set()
    for st in statements:
        text = _statement_text(st)
        if not text or text in seen:
            continue
        seen.add(text)
        items.append(ShadowItem(text=text, status_quo_decision="kept"))
    return items


def proxy_vs_outcome_items(statements: list[dict[str, Any]]) -> list[ShadowItem]:
    """one item per distinct prior statement; status quo is the frozen keyword rule."""
    items: list[ShadowItem] = []
    seen: set[str] = set()
    for st in statements:
        text = _statement_text(st)
        if not text or text in seen:
            continue
        seen.add(text)
        items.append(ShadowItem(text=text, status_quo_decision=proxy_status_quo(text)))
    return items
