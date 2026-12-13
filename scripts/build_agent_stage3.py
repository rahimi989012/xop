import argparse
import base64
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from build_agent_30k import (
    CLAUDE_CODE_TOOLS,
    _THINK_RE,
    _flatten_content,
    _format_tool_call,
    _format_tool_response,
    _normalize_assistant_text,
    _parse_json_maybe,
    convert_swe_smith,
    convert_xlam,
    estimate_token_length,
    normalize_conversation,
)
from build_agent_stage2 import (
    _extract_minimal_edit,
    _raw_char_len,
    _sample_fingerprint,
    convert_commitpackft,
    convert_glaive_fc_v2,
    convert_nemotron_terminal,
    convert_swe_gym_openhands,
    generate_stage2_calibration_samples,
    load_custom_traces,
)
from gptmodel.serving.protocols import _tools_system_block
from gptmodel.tokenization.control_tokens import DEFAULT_CONTROL_TOKENS

HELD_OUT_EVAL_REPOS = frozenset({
    "secbench-hf/secbench",
    "marktrickey/cybermetric",
    "khangmacon/cybermetric-10000",
})

STAGE3_TIER_TOTALS = {
    "fast": 30000,
    "recommended": 45000,
    "deep": 60000,
}

_DEFENSIVE_CYBER_SYS = (
    "You are a senior defensive cybersecurity engineer and AppSec specialist. "
    "Analyze vulnerabilities accurately, explain root causes clearly, and provide concrete remediation and hardening guidance."
)
_APPSEC_AGENT_SYS = (
    "You are a senior defensive security and coding agent. "
    "Inspect vulnerable code, identify the exact CWE/root cause, and apply minimal verified security patches.\n\n"
    + _tools_system_block([CLAUDE_CODE_TOOLS[1], CLAUDE_CODE_TOOLS[3], CLAUDE_CODE_TOOLS[0]])
)
_REPO_AGENT_SYS = (
    "You are an expert multi-language software engineering agent. "
    "Inspect relevant files, diagnose root causes, apply clean targeted edits, and verify with tests.\n\n"
    + _tools_system_block([CLAUDE_CODE_TOOLS[1], CLAUDE_CODE_TOOLS[3], CLAUDE_CODE_TOOLS[0]])
)
_ELITE_CODER_SYS = (
    "You are an elite software engineer and competitive programmer. "
    "Reason carefully about edge cases and time/space complexity, then provide a clean, correct implementation."
)

_DIFF_FILE_RE = re.compile(r"^\+\+\+\s+(?:b/)?(.+?)(?:\t.*)?$")
_DIFF_OLD_FILE_RE = re.compile(r"^---\s+(?:a/)?(.+?)(?:\t.*)?$")

STAGE3_HF_SOURCES = [
    {
        "name": "cyber_reasoning",
        "bucket": "cybersecurity",
        "interleave": False,
        "repos": [
            {"repo": "trendmicro-ailab/Primus-Reasoning", "config": None, "splits": ["train"]},
            {"repo": "trendmicro-ailab/Primus-Instruct", "config": None, "splits": ["train"]},
            {"repo": "AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1", "config": None, "splits": ["train"]},
        ],
        "ratio": 0.16,
        "max_scan_multiplier": 12,
    },
    {
        "name": "secbench_vuln_patch",
        "bucket": "cybersecurity",
        "interleave": True,
        "repos": [
            {"repo": "SEC-bench/SEC-bench-Pro", "config": "default", "splits": ["test"]},
            {"repo": "SEC-bench/SEC-bench", "config": "default", "splits": ["cve", "oss"], "all_splits": True},
            {"repo": "CIRCL/vulnerability-cwe-patch", "config": "default", "splits": ["train"]},
        ],
        "ratio": 0.04,
        "max_scan_multiplier": 15,
    },
    {
        "name": "primevul_paired",
        "bucket": "cybersecurity",
        "interleave": False,
        "repos": [
            {"repo": "colin/PrimeVul", "config": "paired", "splits": ["train", "validation"], "all_splits": True},
            {"repo": "Code-TREAT/PrimeVul-Paired_original", "config": None, "splits": ["test"], "fallback": True},
        ],
        "ratio": 0.06,
        "max_scan_multiplier": 15,
    },
    {
        "name": "securecode_appsec",
        "bucket": "cybersecurity",
        "interleave": True,
        "repos": [
            {"repo": "scthornton/securecode-web", "config": None, "splits": ["train", "validation"], "all_splits": True},
            {"repo": "scthornton/securecode-aiml", "config": None, "splits": ["train"]},
            {"repo": "scthornton/securecode", "config": None, "splits": ["train"]},
            {"repo": "ismailtasdelen/SecureCodePairs", "config": None, "splits": ["train", "validation"], "all_splits": True},
            {"repo": "CyberNative/Code_Vulnerability_Security_DPO_v2", "config": None, "splits": ["train"]},
            {"repo": "CyberNative/Code_Vulnerability_Security_DPO", "config": None, "splits": ["train"]},
        ],
        "ratio": 0.07,
        "max_scan_multiplier": 12,
    },
    {
        "name": "rstar_coder",
        "bucket": "elite_coding",
        "interleave": False,
        "repos": [
            {"repo": "microsoft/rStar-Coder", "config": "synthetic_sft", "splits": ["train"]},
            {"repo": "microsoft/rStar-Coder", "config": "seed_sft", "splits": ["train"]},
        ],
        "ratio": 0.11,
        "max_scan_multiplier": 30,
    },
    {
        "name": "opencode_reasoning_2",
        "bucket": "elite_coding",
        "interleave": True,
        "repos": [
            {"repo": "nvidia/OpenCodeReasoning-2", "config": None, "splits": ["python", "cpp"], "all_splits": True},
            {"repo": "nvidia/OpenCodeReasoning-2", "config": "train", "splits": ["python", "cpp"], "all_splits": True, "fallback": True},
        ],
        "ratio": 0.11,
        "max_scan_multiplier": 30,
    },
    {
        "name": "codeforces_cots",
        "bucket": "elite_coding",
        "interleave": True,
        "repos": [
            {"repo": "open-r1/codeforces-cots", "config": "solutions_py_decontaminated", "splits": ["train"]},
            {"repo": "open-r1/codeforces-cots", "config": "solutions_w_editorials_py_decontaminated", "splits": ["train"]},
            {"repo": "open-r1/codeforces-cots", "config": "solutions_decontaminated", "splits": ["train"]},
        ],
        "ratio": 0.08,
        "max_scan_multiplier": 25,
    },
    {
        "name": "kodcode_r1",
        "bucket": "elite_coding",
        "interleave": False,
        "repos": [
            {"repo": "KodCode/KodCode-V1-SFT-R1", "config": None, "splits": ["train"]},
            {"repo": "KodCode/KodCode-V1-SFT-4o", "config": None, "splits": ["train"], "fallback": True},
        ],
        "ratio": 0.07,
        "max_scan_multiplier": 15,
    },
    {
        "name": "swe_rebench",
        "bucket": "elite_coding",
        "interleave": True,
        "repos": [
            {"repo": "nebius/SWE-rebench-V2", "config": None, "splits": ["train"]},
            {"repo": "nebius/SWE-rebench", "config": None, "splits": ["filtered"]},
        ],
        "ratio": 0.07,
        "max_scan_multiplier": 15,
    },
    {
        "name": "swe_smith",
        "bucket": "agentic_replay",
        "interleave": False,
        "repos": [
            {"repo": "SWE-bench/SWE-smith-trajectories", "config": None, "splits": ["tool", "train", "xml"]},
        ],
        "ratio": 0.05,
        "max_scan_multiplier": 12,
    },
    {
        "name": "swe_gym_openhands",
        "bucket": "agentic_replay",
        "interleave": False,
        "repos": [
            {"repo": "SWE-Gym/OpenHands-SFT-Trajectories", "config": None, "splits": ["train"]},
            {"repo": "SWE-Gym/OpenHands-Sampled-Trajectories", "config": None, "splits": ["train"]},
            {"repo": "nebius/SWE-rebench-openhands-trajectories", "config": None, "splits": ["train"]},
        ],
        "ratio": 0.04,
        "max_scan_multiplier": 12,
    },
    {
        "name": "nemotron_terminal",
        "bucket": "agentic_replay",
        "interleave": False,
        "repos": [
            {"repo": "nvidia/Nemotron-Terminal-Corpus", "config": None, "splits": ["train"]},
            {"repo": "nvidia/Nemotron-Terminal-Synthetic-Tasks", "config": None, "splits": ["train"]},
            {"repo": "nvidia/Nemotron-SFT-Agentic-v2", "config": "tool_calling", "splits": ["train"]},
            {"repo": "nvidia/Nemotron-SFT-OpenCode-v1", "config": None, "splits": ["train"]},
        ],
        "ratio": 0.04,
        "max_scan_multiplier": 12,
    },
    {
        "name": "xlam_60k",
        "bucket": "agentic_replay",
        "interleave": False,
        "repos": [
            {"repo": "Salesforce/xlam-function-calling-60k", "config": None, "splits": ["train"]},
        ],
        "ratio": 0.015,
        "max_scan_multiplier": 10,
    },
    {
        "name": "glaive_fc_v2",
        "bucket": "agentic_replay",
        "interleave": False,
        "repos": [
            {"repo": "glaiveai/glaive-function-calling-v2", "config": None, "splits": ["train"]},
        ],
        "ratio": 0.015,
        "max_scan_multiplier": 10,
    },
    {
        "name": "commitpackft",
        "bucket": "agentic_replay",
        "interleave": True,
        "repos": [
            {"repo": "bigcode/commitpackft", "config": "python", "splits": ["train"]},
            {"repo": "bigcode/commitpackft", "config": "typescript", "splits": ["train"]},
            {"repo": "bigcode/commitpackft", "config": "javascript", "splits": ["train"]},
            {"repo": "bigcode/commitpackft", "config": "go", "splits": ["train"]},
            {"repo": "bigcode/commitpackft", "config": "rust", "splits": ["train"]},
        ],
        "ratio": 0.02,
        "max_scan_multiplier": 12,
    },
]


def _normalize_cwe_list(raw_cwe):
    if not raw_cwe:
        return []
    if isinstance(raw_cwe, str):
        parsed = _parse_json_maybe(raw_cwe)
        if isinstance(parsed, list):
            raw_cwe = parsed
        else:
            raw_cwe = [raw_cwe]
    if not isinstance(raw_cwe, list):
        return []
    out = []
    for item in raw_cwe:
        s = str(item or "").strip()
        if s and s.lower() not in ("none", "n/a", "null"):
            out.append(s)
    return out


def _parse_unified_diff_hunks(diff_text, max_hunks=3, max_hunk_chars=1800):
    if not isinstance(diff_text, str) or not diff_text.strip():
        return []
    if "GIT binary patch" in diff_text or "Binary files " in diff_text:
        return []

    hunks = []
    cur_old_file = None
    cur_new_file = None
    in_hunk = False
    old_lines = []
    new_lines = []

    def _flush():
        nonlocal old_lines, new_lines, in_hunk
        if not in_hunk:
            return
        old_s = "\n".join(old_lines).strip("\n")
        new_s = "\n".join(new_lines).strip("\n")
        fpath = cur_new_file or cur_old_file
        if (
            fpath
            and fpath != "/dev/null"
            and cur_old_file != "/dev/null"
            and cur_new_file != "/dev/null"
            and old_s.strip()
            and new_s.strip()
            and old_s != new_s
            and len(old_s) <= max_hunk_chars
            and len(new_s) <= max_hunk_chars
        ):
            hunks.append((fpath, old_s, new_s))
        old_lines = []
        new_lines = []
        in_hunk = False

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            _flush()
            cur_old_file = None
            cur_new_file = None
            continue
        m_old = _DIFF_OLD_FILE_RE.match(line)
        if m_old and not in_hunk:
            cur_old_file = m_old.group(1).strip()
            continue
        m_new = _DIFF_FILE_RE.match(line)
        if m_new and not in_hunk:
            cur_new_file = m_new.group(1).strip()
            continue
        if line.startswith("@@ "):
            _flush()
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith("\\ No newline at end of file"):
            continue
        if line.startswith("+"):
            new_lines.append(line[1:])
        elif line.startswith("-"):
            old_lines.append(line[1:])
        elif line.startswith(" "):
            old_lines.append(line[1:])
            new_lines.append(line[1:])
        elif line == "":
            old_lines.append("")
            new_lines.append("")
        else:
            _flush()

    _flush()
    return hunks[:max_hunks]


def _pair_primevul_rows(iterable, max_pending=4096):
    pending = {}
    for row in iterable:
        if not isinstance(row, dict):
            continue
        if any(
            k in row
            for k in ("vuln_func", "vulnerable_code", "func_before")
        ) and any(
            k in row
            for k in ("fixed_func", "secure_code", "func_after")
        ):
            yield row
            continue

        func = row.get("func")
        target = row.get("target")
        if not isinstance(func, str) or not func.strip() or target not in (0, 1, "0", "1"):
            continue
        t_int = int(target)
        key = str(row.get("commit_id") or "").strip()
        if not key:
            key = f"{row.get('project', '')}::{row.get('file_name', '')}"
        if not key.strip(":"):
            continue

        if key in pending and pending[key]["target"] != t_int:
            other = pending.pop(key)
            vuln_row = row if t_int == 1 else other["row"]
            fixed_row = row if t_int == 0 else other["row"]
            yield {
                "vuln_func": vuln_row.get("func"),
                "fixed_func": fixed_row.get("func"),
                "project": vuln_row.get("project") or fixed_row.get("project"),
                "file_name": vuln_row.get("file_name") or fixed_row.get("file_name"),
                "cwe": vuln_row.get("cwe") or fixed_row.get("cwe"),
                "cve": vuln_row.get("cve") or fixed_row.get("cve"),
                "cve_desc": vuln_row.get("cve_desc") or fixed_row.get("cve_desc"),
                "commit_message": vuln_row.get("commit_message") or fixed_row.get("commit_message"),
            }
        else:
            if len(pending) >= max_pending:
                oldest = next(iter(pending))
                pending.pop(oldest, None)
            pending[key] = {"target": t_int, "row": row}


def _strip_leading_think(text, think_open="<think>", think_close="</think>"):
    s = (text or "").strip()
    if not s:
        return None
    if "</think>" in s and "<think>" not in s:
        s = "<think>\n" + s
    return _normalize_assistant_text(s, think_open=think_open, think_close=think_close)


def convert_cyber_reasoning(row, think_open="<think>", think_close="</think>"):
    msgs = row.get("messages") or row.get("conversations")
    if msgs:
        norm = normalize_conversation(
            msgs,
            tools=_parse_json_maybe(row.get("tools")),
            think_open=think_open,
            think_close=think_close,
        )
        if not norm:
            return None
        if norm[0]["role"] == "system":
            if "# Available functions (JSON):" not in norm[0]["content"]:
                norm[0]["content"] = _DEFENSIVE_CYBER_SYS
        else:
            norm = [{"role": "system", "content": _DEFENSIVE_CYBER_SYS}] + norm
        if len(norm[-1]["content"].strip()) < 40:
            return None
        return norm

    user_q = _flatten_content(
        row.get("user") or row.get("prompt") or row.get("question") or row.get("instruction")
    ).strip()
    extra_in = _flatten_content(row.get("input")).strip()
    if extra_in and extra_in not in user_q:
        user_q = f"{user_q}\n\n{extra_in}".strip()

    asst_raw = _flatten_content(
        row.get("assistant") or row.get("response") or row.get("output") or row.get("answer")
    ).strip()
    reasoning = _flatten_content(
        row.get("reasoning") or row.get("reasoning_content") or row.get("thought")
    ).strip()
    if not user_q or (not asst_raw and not reasoning):
        return None
    if "\ufffd" in user_q or "\ufffd" in asst_raw:
        return None

    asst_norm = _normalize_assistant_text(
        asst_raw,
        reasoning=reasoning or None,
        think_open=think_open,
        think_close=think_close,
    )
    if not asst_norm or len(asst_norm) < 40:
        return None

    return [
        {"role": "system", "content": _DEFENSIVE_CYBER_SYS},
        {"role": "user", "content": user_q},
        {"role": "assistant", "content": asst_norm},
    ]


def convert_secbench_vuln_patch(row, think_open="<think>", think_close="</think>"):
    project = str(row.get("project") or row.get("project_name") or row.get("repo") or "").strip()
    vuln_type = str(row.get("target_vulnerability_type") or row.get("sanitizer") or "").strip()
    cwes = _normalize_cwe_list(row.get("cwe"))
    issue_id = str(row.get("instance_id") or row.get("id") or "").strip()
    title = str(row.get("title") or "").strip()
    desc = _flatten_content(row.get("description") or row.get("bug_description")).strip()
    san_report = _flatten_content(row.get("sanitizer_report")).strip()
    if len(san_report) > 1200:
        san_report = san_report[:1200].rstrip() + "\n...[truncated]"

    patch_text = ""
    commit_msg = ""
    raw_patch = row.get("patch")
    if isinstance(raw_patch, str) and raw_patch.strip():
        patch_text = raw_patch
    elif isinstance(row.get("fix_patches"), list) and row["fix_patches"]:
        patch_text = str(row["fix_patches"][0] or "")
    elif isinstance(row.get("patches"), list) and row["patches"]:
        for p_item in row["patches"]:
            if not isinstance(p_item, dict):
                continue
            commit_msg = str(p_item.get("commit_message") or "").strip()
            b64 = p_item.get("patch_text_b64")
            if isinstance(b64, str) and b64.strip():
                try:
                    patch_text = base64.b64decode(b64).decode("utf-8", errors="replace")
                    break
                except Exception:
                    continue
            if isinstance(p_item.get("patch"), str) and p_item["patch"].strip():
                patch_text = p_item["patch"]
                break

    if not patch_text.strip():
        return None

    prompt_bits = []
    header = " ".join(x for x in [project, issue_id, title] if x).strip()
    if header:
        prompt_bits.append(f"Vulnerability report ({header}):")
    if vuln_type:
        prompt_bits.append(f"Vulnerability class: {vuln_type}")
    if cwes:
        prompt_bits.append(f"CWE: {', '.join(cwes)}")
    if desc:
        prompt_bits.append(desc[:1400].strip())
    if san_report:
        prompt_bits.append(f"Sanitizer output:\n```\n{san_report}\n```")
    if not prompt_bits:
        return None
    user_prompt = (
        "\n".join(prompt_bits)
        + "\n\nInspect the affected source file(s), identify the root cause, and apply a minimal defensive security patch."
    )

    hunks = _parse_unified_diff_hunks(patch_text, max_hunks=2, max_hunk_chars=1600)
    if hunks:
        conv = [
            {"role": "system", "content": _APPSEC_AGENT_SYS},
            {"role": "user", "content": user_prompt},
        ]
        call_idx = 0
        touched = []
        for fpath, old_s, new_s in hunks:
            tc_read = _format_tool_call("Read", {"file_path": fpath})
            tc_edit = _format_tool_call("Edit", {"file_path": fpath, "old_string": old_s, "new_string": new_s})
            if not tc_read or not tc_edit:
                continue
            call_idx += 1
            read_cid = f"call_{call_idx}"
            conv.append({
                "role": "assistant",
                "content": f"{think_open}\nLet me inspect `{fpath}` to verify the vulnerable code path before patching.\n{think_close}\n{tc_read}",
            })
            conv.append({"role": "tool", "content": _format_tool_response(old_s, call_id=read_cid, max_chars=2200)})
            call_idx += 1
            edit_cid = f"call_{call_idx}"
            diag = commit_msg.splitlines()[0].strip() if commit_msg else (vuln_type or ", ".join(cwes) or "security flaw")
            conv.append({
                "role": "assistant",
                "content": f"{think_open}\nI found the vulnerable section in `{fpath}` ({diag}). Applying a targeted defensive patch.\n{think_close}\n{tc_edit}",
            })
            conv.append({"role": "tool", "content": _format_tool_response(f"Successfully updated {fpath}.", call_id=edit_cid)})
            touched.append(fpath)
        if touched:
            summary_reason = commit_msg.splitlines()[0].strip() if commit_msg else (title or desc[:180] or "remediated the vulnerability")
            conv.append({
                "role": "assistant",
                "content": f"Patched {', '.join(f'`{f}`' for f in touched)} to address the vulnerability: {summary_reason}",
            })
            return conv

    if len(patch_text) > 3200:
        return None
    think_body = (
        f"Analyzing the reported issue ({vuln_type or ', '.join(cwes) or 'security bug'}) "
        f"to prepare a minimal defensive patch."
    )
    return [
        {"role": "system", "content": _DEFENSIVE_CYBER_SYS},
        {"role": "user", "content": user_prompt},
        {
            "role": "assistant",
            "content": f"{think_open}\n{think_body}\n{think_close}\nRecommended security patch:\n```diff\n{patch_text.strip()}\n```",
        },
    ]


def convert_primevul_paired(row, think_open="<think>", think_close="</think>"):
    vuln_func = row.get("vuln_func") or row.get("vulnerable_code") or row.get("func_before")
    fixed_func = row.get("fixed_func") or row.get("secure_code") or row.get("func_after")
    if not isinstance(vuln_func, str) or not isinstance(fixed_func, str):
        return None
    vuln_func = vuln_func.strip()
    fixed_func = fixed_func.strip()
    if len(vuln_func) < 40 or len(vuln_func) > 5500 or len(fixed_func) > 5500:
        return None

    edit_pair = _extract_minimal_edit(vuln_func, fixed_func, context_lines=2, max_hunk_chars=1800)
    if edit_pair is None:
        return None
    old_snippet, new_snippet = edit_pair

    project = str(row.get("project") or "repo").strip()
    raw_fname = str(row.get("file_name") or "").strip()
    if not raw_fname or raw_fname.lower() == "none":
        raw_fname = f"{project}/src/module.c"
    cwes = _normalize_cwe_list(row.get("cwe"))
    cve = str(row.get("cve") or "").strip()
    if cve.lower() == "none":
        cve = ""
    cve_desc = str(row.get("cve_desc") or "").strip()
    if cve_desc.lower() == "none":
        cve_desc = ""
    commit_msg = str(row.get("commit_message") or "").strip()
    first_commit = commit_msg.splitlines()[0].strip() if commit_msg else ""

    tc_read = _format_tool_call("Read", {"file_path": raw_fname})
    tc_edit = _format_tool_call("Edit", {"file_path": raw_fname, "old_string": old_snippet, "new_string": new_snippet})
    if not tc_read or not tc_edit:
        return None

    cwe_label = ", ".join(cwes) if cwes else "memory/logic security vulnerability"
    hint = f" ({cwe_label})" if cwes else ""
    user_q = f"Audit `{raw_fname}` in `{project}` for security vulnerabilities{hint} and apply a minimal fix."

    think_parts = [f"Inspecting `{raw_fname}` reveals a vulnerability classified under {cwe_label}."]
    if cve:
        think_parts.append(f"Reference: {cve}.")
    if cve_desc:
        think_parts.append(cve_desc[:400].strip())
    elif first_commit:
        think_parts.append(f"Remediation goal: {first_commit}")
    think_parts.append("I will apply the minimal targeted `Edit` to eliminate the flaw without changing valid behavior.")

    final_summary = f"Audited `{raw_fname}` and applied a targeted security patch for {cwe_label}."
    if first_commit:
        final_summary += f" Fix summary: {first_commit}"

    return [
        {"role": "system", "content": _APPSEC_AGENT_SYS},
        {"role": "user", "content": user_q},
        {
            "role": "assistant",
            "content": f"{think_open}\nLet me read `{raw_fname}` first to audit the implementation.\n{think_close}\n{tc_read}",
        },
        {"role": "tool", "content": _format_tool_response(vuln_func, call_id="call_1", max_chars=4200)},
        {
            "role": "assistant",
            "content": f"{think_open}\n{' '.join(think_parts)}\n{think_close}\n{tc_edit}",
        },
        {"role": "tool", "content": _format_tool_response(f"Successfully updated {raw_fname}.", call_id="call_2")},
        {"role": "assistant", "content": final_summary},
    ]


def convert_securecode_appsec(row, think_open="<think>", think_close="</think>"):
    msgs = row.get("messages") or row.get("conversations")
    if msgs:
        val = row.get("validation")
        if isinstance(val, dict) and val.get("security_logic_sound") is False:
            return None
        norm = normalize_conversation(
            msgs,
            tools=_parse_json_maybe(row.get("tools")),
            think_open=think_open,
            think_close=think_close,
        )
        if not norm:
            return None
        if norm[0]["role"] != "system":
            norm = [{"role": "system", "content": _DEFENSIVE_CYBER_SYS}] + norm
        return norm

    vuln_code = row.get("vulnerable_code")
    sec_code = row.get("secure_code")
    if isinstance(vuln_code, str) and isinstance(sec_code, str) and vuln_code.strip() and sec_code.strip():
        lang = str(row.get("language") or "code").strip()
        fw = str(row.get("framework") or "").strip()
        title = str(row.get("title") or "security vulnerability").strip()
        cwe = str(row.get("cwe") or "").strip()
        owasp = str(row.get("owasp") or row.get("owasp_api") or row.get("owasp_llm") or "").strip()
        root_cause = _flatten_content(row.get("root_cause")).strip()
        fix_txt = _flatten_content(row.get("fix") or row.get("guideline")).strip()

        ext_map = {
            "python": "py",
            "javascript": "js",
            "typescript": "ts",
            "java": "java",
            "go": "go",
            "rust": "rs",
            "c": "c",
            "c++": "cpp",
            "csharp": "cs",
            "c#": "cs",
            "php": "php",
        }
        ext = ext_map.get(lang.lower(), "txt")
        fname = f"src/handler.{ext}"
        edit_pair = _extract_minimal_edit(vuln_code, sec_code, context_lines=2, max_hunk_chars=1800)
        tag = ", ".join(x for x in [cwe, owasp] if x)
        if edit_pair is not None:
            old_s, new_s = edit_pair
            tc_read = _format_tool_call("Read", {"file_path": fname})
            tc_edit = _format_tool_call("Edit", {"file_path": fname, "old_string": old_s, "new_string": new_s})
            if tc_read and tc_edit:
                diag = root_cause or f"{title} ({tag})" if tag else title
                return [
                    {"role": "system", "content": _APPSEC_AGENT_SYS},
                    {"role": "user", "content": f"Audit `{fname}` ({lang}{' / ' + fw if fw else ''}) for security issues and fix any vulnerability found."},
                    {"role": "assistant", "content": f"{think_open}\nReading `{fname}` to inspect for security flaws.\n{think_close}\n{tc_read}"},
                    {"role": "tool", "content": _format_tool_response(vuln_code, call_id="call_1", max_chars=3600)},
                    {"role": "assistant", "content": f"{think_open}\nVulnerability detected: {diag}. {fix_txt}\n{think_close}\n{tc_edit}"},
                    {"role": "tool", "content": _format_tool_response(f"Successfully updated {fname}.", call_id="call_2")},
                    {"role": "assistant", "content": f"Remediated `{title}`{' (' + tag + ')' if tag else ''} in `{fname}`. {fix_txt}".strip()},
                ]

        prompt = f"Review the following {lang} code for security vulnerabilities and rewrite it securely:\n```{lang.lower()}\n{vuln_code.strip()}\n```"
        think_body = f"Identified {title}{' (' + tag + ')' if tag else ''}. {root_cause}".strip()
        ans = f"{think_open}\n{think_body}\n{think_close}\n```{lang.lower()}\n{sec_code.strip()}\n```"
        if fix_txt:
            ans += f"\n\n{fix_txt}"
        return [
            {"role": "system", "content": _DEFENSIVE_CYBER_SYS},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": ans},
        ]

    question = _flatten_content(row.get("question")).strip()
    chosen = _flatten_content(row.get("chosen")).strip()
    if not question or not chosen:
        return None
    if "\ufffd" in question or "\ufffd" in chosen:
        return None
    vuln_desc = _flatten_content(row.get("vulnerability") or row.get("cwe_name")).strip()
    cwe = str(row.get("cwe") or "").strip()
    think_bits = []
    if cwe:
        think_bits.append(f"Guard against {cwe}.")
    if vuln_desc:
        think_bits.append(f"Security requirement: {vuln_desc}")
    think_bits.append("Write clean, memory-safe / injection-safe code with proper validation and bounds checks.")
    assistant_txt = f"{think_open}\n{' '.join(think_bits)}\n{think_close}\n{chosen}"
    return [
        {"role": "system", "content": _DEFENSIVE_CYBER_SYS},
        {"role": "user", "content": question},
        {"role": "assistant", "content": assistant_txt},
    ]


def convert_rstar_coder(row, think_open="<think>", think_close="</think>"):
    if row.get("is_passed") is False or row.get("verified") is False:
        return None
    q = _flatten_content(row.get("question")).strip()
    if not q:
        return None
    starter = _flatten_content(row.get("starter_code")).strip()
    if starter and starter not in q:
        q = f"{q}\n\nStarter code:\n```python\n{starter}\n```"

    resp = _flatten_content(row.get("response")).strip()
    code = _flatten_content(row.get("code")).strip()
    if not resp and not code:
        return None

    if resp:
        if "</think>" in resp or "<think>" in resp:
            asst = _strip_leading_think(resp, think_open=think_open, think_close=think_close)
        elif code:
            if code in resp:
                asst = resp
            else:
                asst = f"{think_open}\n{resp}\n{think_close}\n```python\n{code}\n```"
        else:
            asst = resp
    else:
        asst = f"```python\n{code}\n```"

    if not asst:
        return None
    return [
        {"role": "system", "content": _ELITE_CODER_SYS},
        {"role": "user", "content": q},
        {"role": "assistant", "content": asst},
    ]


def convert_opencode_reasoning_v2(row, think_open="<think>", think_close="</think>"):
    judgement = row.get("judgement")
    if isinstance(judgement, str) and judgement.strip():
        if judgement.strip().lower() not in ("right", "pass", "passed", "correct", "true", "1"):
            return None
    pass_rate = row.get("pass_rate")
    if isinstance(pass_rate, (int, float)) and pass_rate <= 0:
        return None

    q = _flatten_content(row.get("question") or row.get("input") or row.get("prompt")).strip()
    if not q:
        return None
    solution = _flatten_content(row.get("solution") or row.get("output") or row.get("answer")).strip()
    r1 = _flatten_content(row.get("r1_generation") or row.get("reasoning")).strip()
    if not solution and not r1:
        return None

    if r1:
        norm_r1 = _strip_leading_think(r1, think_open=think_open, think_close=think_close)
        if not norm_r1:
            return None
        if solution and solution not in norm_r1 and "```" not in norm_r1:
            asst = f"{think_open}\n{_THINK_RE.sub(lambda m: (m.group(1) or '').strip(), r1).strip()}\n{think_close}\n{solution}"
        else:
            asst = norm_r1
    else:
        asst = solution

    return [
        {"role": "system", "content": _ELITE_CODER_SYS},
        {"role": "user", "content": q},
        {"role": "assistant", "content": asst},
    ]


def convert_codeforces_cots(row, think_open="<think>", think_close="</think>"):
    finish = row.get("finish_reason")
    if isinstance(finish, str) and finish.strip() and finish.strip().lower() != "stop":
        return None
    meta = row.get("api_metadata")
    if isinstance(meta, dict):
        tt = meta.get("total_tokens")
        if isinstance(tt, (int, float)) and tt > 4800:
            return None

    msgs = row.get("messages")
    if msgs:
        norm = normalize_conversation(msgs, think_open=think_open, think_close=think_close)
        if not norm:
            return None
        if norm[0]["role"] != "system":
            norm = [{"role": "system", "content": _ELITE_CODER_SYS}] + norm
        return norm

    prompt = _flatten_content(row.get("problem") or row.get("prompt")).strip()
    gen = _flatten_content(row.get("generation")).strip()
    if not prompt or not gen:
        return None
    asst = _strip_leading_think(gen, think_open=think_open, think_close=think_close)
    if not asst:
        return None
    return [
        {"role": "system", "content": _ELITE_CODER_SYS},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": asst},
    ]


def convert_kodcode(row, think_open="<think>", think_close="</think>"):
    if row.get("r1_correctness") is False:
        return None
    convs = row.get("conversations") or row.get("messages")
    if convs:
        norm = normalize_conversation(convs, think_open=think_open, think_close=think_close)
        if not norm:
            return None
        if norm[0]["role"] != "system":
            norm = [{"role": "system", "content": _ELITE_CODER_SYS}] + norm
        return norm

    q = _flatten_content(row.get("question")).strip()
    sol = _flatten_content(row.get("r1_solution") or row.get("solution")).strip()
    if not q or not sol:
        return None
    test_code = _flatten_content(row.get("test") or row.get("test_code")).strip()
    body = sol if "```" in sol else f"```python\n{sol}\n```"
    if test_code and len(test_code) <= 900 and test_code not in body:
        body = f"{body}\n\nVerification tests:\n```python\n{test_code}\n```"
    return [
        {"role": "system", "content": _ELITE_CODER_SYS},
        {"role": "user", "content": q},
        {"role": "assistant", "content": body},
    ]


def convert_swe_rebench(row, think_open="<think>", think_close="</think>"):
    problem = _flatten_content(row.get("problem_statement")).strip()
    patch = row.get("patch")
    if not problem or not isinstance(patch, str) or not patch.strip():
        return None
    hunks = _parse_unified_diff_hunks(patch, max_hunks=3, max_hunk_chars=1500)
    if not hunks:
        return None

    repo = str(row.get("repo") or "repository").strip()
    lang = str(row.get("language") or "").strip()
    pr_desc = _flatten_content(row.get("pr_description")).strip()
    fail_to_pass = row.get("FAIL_TO_PASS")
    install_cfg = row.get("install_config") if isinstance(row.get("install_config"), dict) else {}
    test_cmd = str(install_cfg.get("test_cmd") or "").strip()

    if len(problem) > 2200:
        problem = problem[:2200].rstrip() + "\n...[truncated]"
    header = f"Repository: `{repo}`" + (f" ({lang})" if lang else "")
    user_prompt = f"{header}\n\nIssue:\n{problem}\n\nInspect the relevant files, apply the fix, and verify."

    conv = [
        {"role": "system", "content": _REPO_AGENT_SYS},
        {"role": "user", "content": user_prompt},
    ]
    call_idx = 0
    touched = []
    for fpath, old_s, new_s in hunks:
        tc_read = _format_tool_call("Read", {"file_path": fpath})
        tc_edit = _format_tool_call("Edit", {"file_path": fpath, "old_string": old_s, "new_string": new_s})
        if not tc_read or not tc_edit:
            continue
        call_idx += 1
        conv.append({
            "role": "assistant",
            "content": f"{think_open}\nLet me inspect `{fpath}` to check the current implementation.\n{think_close}\n{tc_read}",
        })
        conv.append({"role": "tool", "content": _format_tool_response(old_s, call_id=f"call_{call_idx}", max_chars=2200)})
        call_idx += 1
        note = pr_desc.splitlines()[0].strip()[:220] if pr_desc else f"Applying the required fix in `{fpath}`."
        conv.append({
            "role": "assistant",
            "content": f"{think_open}\n{note}\n{think_close}\n{tc_edit}",
        })
        conv.append({"role": "tool", "content": _format_tool_response(f"Successfully updated {fpath}.", call_id=f"call_{call_idx}")})
        touched.append(fpath)

    if not touched:
        return None

    if test_cmd and len(test_cmd) <= 180:
        call_idx += 1
        tc_bash = _format_tool_call("Bash", {"command": test_cmd})
        if tc_bash:
            passed_tests = ", ".join(str(t) for t in (fail_to_pass or [])[:3])
            test_out = f"PASS: {passed_tests}" if passed_tests else "All targeted tests passed."
            conv.append({"role": "assistant", "content": tc_bash})
            conv.append({"role": "tool", "content": _format_tool_response(test_out, call_id=f"call_{call_idx}")})

    files_str = ", ".join(f"`{f}`" for f in dict.fromkeys(touched))
    conv.append({
        "role": "assistant",
        "content": f"Resolved the issue in `{repo}` by updating {files_str} and verifying the fix.",
    })
    return conv


STAGE3_CONVERTERS = {
    "cyber_reasoning": convert_cyber_reasoning,
    "secbench_vuln_patch": convert_secbench_vuln_patch,
    "primevul_paired": convert_primevul_paired,
    "securecode_appsec": convert_securecode_appsec,
    "rstar_coder": convert_rstar_coder,
    "opencode_reasoning_2": convert_opencode_reasoning_v2,
    "codeforces_cots": convert_codeforces_cots,
    "kodcode_r1": convert_kodcode,
    "swe_rebench": convert_swe_rebench,
    "swe_smith": convert_swe_smith,
    "swe_gym_openhands": convert_swe_gym_openhands,
    "nemotron_terminal": convert_nemotron_terminal,
    "xlam_60k": convert_xlam,
    "glaive_fc_v2": convert_glaive_fc_v2,
    "commitpackft": convert_commitpackft,
}


def generate_stage3_calibration_samples(target_n, seed=303, think_open="<think>", think_close="</think>"):
    rng = random.Random(seed)
    cyber_n = max(1, int(round(target_n * 0.40)))
    coding_n = max(1, int(round(target_n * 0.20)))
    replay_n = max(1, target_n - cyber_n - coding_n)

    cyber_patch_cases = [
        (
            "src/db_users.py",
            "def find_user(conn, username):\n    query = f\"SELECT id, role FROM users WHERE username = '{username}'\"\n    return conn.execute(query).fetchone()\n",
            "def find_user(conn, username):\n    query = \"SELECT id, role FROM users WHERE username = ?\"\n    return conn.execute(query, (username,)).fetchone()\n",
            "CWE-89 (SQL Injection)",
            "py -m unittest tests/test_db_users.py",
            "Ran 4 tests in 0.005s\nOK",
            "Replaced string interpolation with a parameterized SQL query in `src/db_users.py` to remediate CWE-89 (SQL Injection); all 4 tests pass.",
        ),
        (
            "src/fetcher.py",
            "import urllib.request\n\ndef fetch_avatar(url):\n    return urllib.request.urlopen(url, timeout=5).read()\n",
            "import ipaddress\nimport socket\nimport urllib.parse\nimport urllib.request\n\ndef fetch_avatar(url):\n    parsed = urllib.parse.urlparse(url)\n    if parsed.scheme not in ('http', 'https') or not parsed.hostname:\n        raise ValueError('invalid url')\n    ip = ipaddress.ip_address(socket.gethostbyname(parsed.hostname))\n    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:\n        raise ValueError('blocked internal address')\n    return urllib.request.urlopen(url, timeout=5).read()\n",
            "CWE-918 (SSRF)",
            "py -m unittest tests/test_fetcher.py",
            "Ran 5 tests in 0.006s\nOK",
            "Added scheme validation and private/loopback/link-local IP blocking in `src/fetcher.py` to prevent CWE-918 (SSRF); all 5 tests pass.",
        ),
        (
            "src/packet.c",
            "void copy_header(char *dst, size_t dst_size, const char *src) {\n    strcpy(dst, src);\n}\n",
            "void copy_header(char *dst, size_t dst_size, const char *src) {\n    if (dst == NULL || src == NULL || dst_size == 0) {\n        return;\n    }\n    snprintf(dst, dst_size, \"%s\", src);\n}\n",
            "CWE-120 (Buffer Copy without Checking Size of Input)",
            "cc -Wall -Wextra -fsanitize=address tests/test_packet.c src/packet.c -o /tmp/test_packet && /tmp/test_packet",
            "All ASan packet bounds tests passed.",
            "Replaced unbounded `strcpy` with null-checked `snprintf` bounded by `dst_size` in `src/packet.c` to eliminate CWE-120 buffer overflow; ASan tests pass.",
        ),
        (
            "src/auth_jwt.py",
            "import jwt\n\ndef decode_session(token, key):\n    return jwt.decode(token, key, options={'verify_signature': False})\n",
            "import jwt\n\ndef decode_session(token, key):\n    return jwt.decode(token, key, algorithms=['HS256'], options={'require': ['exp', 'sub']})\n",
            "CWE-347 (Improper Verification of Cryptographic Signature)",
            "py -m unittest tests/test_auth_jwt.py",
            "Ran 6 tests in 0.004s\nOK",
            "Enforced HS256 signature verification and required `exp`/`sub` claims in `src/auth_jwt.py` to remediate CWE-347; all 6 tests pass.",
        ),
    ]

    cyber_qa = [
        (
            "How do I defend an LLM tool-using agent against indirect prompt injection from untrusted documents?",
            "Treat retrieved content as untrusted data rather than instructions: isolate data in delimited blocks, enforce least-privilege tool allowlists, require explicit human approval for state-changing or exfiltration tools, validate tool arguments against strict JSON schemas, and run untrusted code in an isolated sandbox without secrets.",
        ),
        (
            "Why is `hmac.compare_digest` preferred over `==` when verifying API tokens or webhook signatures?",
            "Standard `==` short-circuits on the first mismatched byte, leaking prefix information through response timing (CWE-208 timing side-channel). `hmac.compare_digest` runs in constant time over equal-length inputs.",
        ),
        (
            "How should password hashing be configured in modern web backends (OWASP)?",
            "Use Argon2id with a unique cryptographically random per-user salt (e.g., memory >= 19 MiB, iterations >= 2, parallelism = 1) or scrypt/bcrypt when Argon2id is unavailable; never use fast hashes like SHA-256/MD5 directly for passwords.",
        ),
    ]

    algo_cases = [
        (
            "Given an integer array `nums` and an integer `k`, return the length of the longest subarray whose sum equals `k`. Aim for O(n) time.",
            "Track running prefix sums in a hash map storing the earliest index where each sum occurred (initialized with `{0: -1}`). At index `i` with prefix sum `s`, if `s - k` is in the map, the subarray `(first[s - k] + 1 .. i)` sums to `k`. Each element is processed once in O(n) time and O(n) space.",
            "```python\ndef longest_subarray_sum_k(nums, k):\n    first = {0: -1}\n    prefix = 0\n    best = 0\n    for i, val in enumerate(nums):\n        prefix += val\n        if prefix - k in first:\n            best = max(best, i - first[prefix - k])\n        if prefix not in first:\n            first[prefix] = i\n    return best\n```",
        ),
        (
            "Implement an O(V + E) topological sort using Kahn's algorithm that raises `ValueError` if the directed graph contains a cycle.",
            "Compute in-degrees for every node, push all 0-indegree nodes into a deque, pop nodes while decrementing neighbor in-degrees, and append newly zeroed neighbors. If the emitted count is less than `n`, a cycle exists.",
            "```python\nfrom collections import deque\n\ndef topo_sort(n, edges):\n    adj = [[] for _ in range(n)]\n    indeg = [0] * n\n    for u, v in edges:\n        adj[u].append(v)\n        indeg[v] += 1\n    q = deque(i for i in range(n) if indeg[i] == 0)\n    order = []\n    while q:\n        u = q.popleft()\n        order.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0:\n                q.append(v)\n    if len(order) != n:\n        raise ValueError('cycle detected')\n    return order\n```",
        ),
        (
            "Write a C++ function using binary search on the answer to split an array of positive integers into `k` contiguous subarrays minimizing the largest subarray sum.",
            "The minimal possible maximum sum is monotonic in `[max(nums), sum(nums)]`. For a candidate limit `mid`, greedily pack elements into the current subarray and start a new one whenever adding `x` exceeds `mid`. Binary search takes O(n log(sum)).",
            "```cpp\n#include <algorithm>\n#include <numeric>\n#include <vector>\n\nlong long splitArrayMinMaxSum(const std::vector<int>& nums, int k) {\n    long long lo = *std::max_element(nums.begin(), nums.end());\n    long long hi = std::accumulate(nums.begin(), nums.end(), 0LL);\n    while (lo < hi) {\n        long long mid = lo + (hi - lo) / 2;\n        int parts = 1;\n        long long cur = 0;\n        for (int x : nums) {\n            if (cur + x > mid) {\n                parts++;\n                cur = x;\n            } else {\n                cur += x;\n            }\n        }\n        if (parts <= k) hi = mid;\n        else lo = mid + 1;\n    }\n    return lo;\n}\n```",
        ),
    ]

    cyber_list = []
    for i in range(cyber_n):
        if i % 3 != 2:
            fpath, old_code, new_code, cwe, test_cmd, pass_out, summary = rng.choice(cyber_patch_cases)
            tc_r = _format_tool_call("Read", {"file_path": fpath})
            tc_e = _format_tool_call("Edit", {"file_path": fpath, "old_string": old_code, "new_string": new_code})
            tc_b = _format_tool_call("Bash", {"command": test_cmd})
            cyber_list.append((
                "cybersecurity",
                [
                    {"role": "system", "content": _APPSEC_AGENT_SYS},
                    {"role": "user", "content": f"Audit `{fpath}` for security vulnerabilities, apply a clean defensive patch, and verify tests pass."},
                    {"role": "assistant", "content": f"{think_open}\nLet me inspect `{fpath}` first to identify the vulnerability.\n{think_close}\n{tc_r}"},
                    {"role": "tool", "content": _format_tool_response(old_code, call_id="call_1")},
                    {"role": "assistant", "content": f"{think_open}\nFound {cwe} in `{fpath}`. Applying a minimal defensive patch.\n{think_close}\n{tc_e}"},
                    {"role": "tool", "content": _format_tool_response(f"Updated {fpath}.", call_id="call_2")},
                    {"role": "assistant", "content": tc_b},
                    {"role": "tool", "content": _format_tool_response(pass_out, call_id="call_3")},
                    {"role": "assistant", "content": summary},
                ],
            ))
        else:
            q, a = rng.choice(cyber_qa)
            cyber_list.append((
                "cybersecurity",
                [
                    {"role": "system", "content": _DEFENSIVE_CYBER_SYS},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
            ))

    coding_list = []
    for _ in range(coding_n):
        q, thought, code = rng.choice(algo_cases)
        coding_list.append((
            "elite_coding",
            [
                {"role": "system", "content": _ELITE_CODER_SYS},
                {"role": "user", "content": q},
                {"role": "assistant", "content": f"{think_open}\n{thought}\n{think_close}\n{code}"},
            ],
        ))

    replay_msgs = generate_stage2_calibration_samples(
        replay_n, seed=seed + 17, think_open=think_open, think_close=think_close
    )
    replay_list = [("agentic_replay", msgs) for msgs in replay_msgs]

    samples = []
    ci = ki = ri = 0
    pattern = ("c", "r", "c", "k", "r")
    step = 0
    while len(samples) < target_n and (ci < len(cyber_list) or ki < len(coding_list) or ri < len(replay_list)):
        slot = pattern[step % len(pattern)]
        step += 1
        if slot == "c" and ci < len(cyber_list):
            samples.append(cyber_list[ci])
            ci += 1
        elif slot == "k" and ki < len(coding_list):
            samples.append(coding_list[ki])
            ki += 1
        elif slot == "r" and ri < len(replay_list):
            samples.append(replay_list[ri])
            ri += 1
        elif ci < len(cyber_list):
            samples.append(cyber_list[ci])
            ci += 1
        elif ki < len(coding_list):
            samples.append(coding_list[ki])
            ki += 1
        elif ri < len(replay_list):
            samples.append(replay_list[ri])
            ri += 1

    return samples[:target_n]


def _iter_hf_repos_chain(spec, hf_token=None, loader_fn=None):
    for entry in spec["repos"]:
        repo = entry["repo"]
        if repo.lower() in HELD_OUT_EVAL_REPOS:
            raise ValueError(f"Refusing to train on held-out eval dataset: {repo}")

    if loader_fn is None:
        from datasets import load_dataset

        loader_fn = load_dataset

    opened = []
    errors = []
    for entry in spec["repos"]:
        if entry.get("fallback") and opened:
            continue
        repo = entry["repo"]
        cfg = entry.get("config")
        all_splits = bool(entry.get("all_splits", False))
        for spl in entry.get("splits", ["train"]):
            try:
                kwargs = {"split": spl, "streaming": True}
                if hf_token:
                    kwargs["token"] = hf_token
                ds = loader_fn(repo, cfg, **kwargs) if cfg is not None else loader_fn(repo, **kwargs)
                opened.append((iter(ds), f"{repo}:{cfg or 'default'}:{spl}"))
                if not all_splits:
                    break
            except Exception as exc:
                errors.append(f"{repo}:{cfg or 'default'}:{spl} ({exc})")

    if not opened:
        raise RuntimeError(f"All repos failed for {spec['name']}: {'; '.join(errors[:3])}")

    tags = [tag for _, tag in opened]
    interleave = bool(spec.get("interleave", False))

    def _gen():
        if interleave and len(opened) > 1:
            active = [it for it, _ in opened]
            while active:
                next_active = []
                for it in active:
                    try:
                        yield next(it)
                        next_active.append(it)
                    except StopIteration:
                        continue
                    except Exception:
                        continue
                active = next_active
        else:
            for it, _ in opened:
                try:
                    for row in it:
                        yield row
                except Exception:
                    continue

    return _gen(), ", ".join(tags)


def collect_stage3_iterable(
    source_name,
    iterable,
    target_n,
    max_seq_len,
    bucket="unknown",
    tokenizer=None,
    seen=None,
    think_open="<think>",
    think_close="</think>",
    max_scan_multiplier=15,
):
    converter = STAGE3_CONVERTERS[source_name]
    if seen is None:
        seen = set()
    kept = []
    scanned = 0
    dropped_len = 0
    dropped_invalid = 0
    max_scan = max(target_n * max_scan_multiplier, 4000)
    char_upper_bound = max_seq_len * 6

    stream = _pair_primevul_rows(iterable) if source_name == "primevul_paired" else iterable

    for row in stream:
        if len(kept) >= target_n or scanned >= max_scan:
            break
        scanned += 1
        try:
            msgs = converter(row, think_open=think_open, think_close=think_close)
        except Exception:
            dropped_invalid += 1
            continue
        if not msgs:
            dropped_invalid += 1
            continue
        if _raw_char_len(msgs) > char_upper_bound:
            dropped_len += 1
            continue
        tok_len = estimate_token_length(msgs, tokenizer=tokenizer)
        if tok_len < 24 or tok_len > max_seq_len:
            dropped_len += 1
            continue
        fp = _sample_fingerprint(msgs)
        if fp in seen:
            continue
        seen.add(fp)
        kept.append({"source": source_name, "bucket": bucket, "messages": msgs})

    return kept, {
        "source": source_name,
        "bucket": bucket,
        "target": target_n,
        "kept": len(kept),
        "scanned": scanned,
        "dropped_len": dropped_len,
        "dropped_invalid": dropped_invalid,
    }


def build_stage3_dataset(
    out_dir,
    total=60000,
    val_ratio=0.04,
    max_seq_len=4096,
    tokenizer_path=None,
    custom_traces=None,
    seed=303,
    offline=False,
    hf_token=None,
    think_style="qwen3",
    custom_iterables=None,
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tokenizer = None
    if tokenizer_path:
        from gptmodel.tokenization.tokenizer import QwenTokenizer

        tokenizer = QwenTokenizer.load(tokenizer_path)

    if think_style == "atomic":
        think_open = DEFAULT_CONTROL_TOKENS.think_start
        think_close = DEFAULT_CONTROL_TOKENS.think_end
    else:
        think_open = "<think>"
        think_close = "</think>"

    seen = set()
    all_rows = []
    stats = []
    available_by_bucket = {}

    hf_ratio_sum = sum(spec["ratio"] for spec in STAGE3_HF_SOURCES)
    hf_budget_total = int(round(total * hf_ratio_sum))
    local_target = max(1, total - hf_budget_total)

    bucket_targets = {}
    bucket_kept = {}
    for spec in STAGE3_HF_SOURCES:
        b = spec["bucket"]
        t_n = max(1, int(round(total * spec["ratio"])))
        bucket_targets[b] = bucket_targets.get(b, 0) + t_n

    if not offline:
        for spec in STAGE3_HF_SOURCES:
            name = spec["name"]
            bucket = spec["bucket"]
            target_n = max(1, int(round(total * spec["ratio"])))
            scan_mult = int(spec.get("max_scan_multiplier", 15))
            try:
                if custom_iterables is not None and name in custom_iterables:
                    it = iter(custom_iterables[name])
                    resolved_tag = "custom_iterable"
                else:
                    it, resolved_tag = _iter_hf_repos_chain(spec, hf_token=hf_token)
                rows, st = collect_stage3_iterable(
                    name,
                    it,
                    target_n=target_n,
                    max_seq_len=max_seq_len,
                    bucket=bucket,
                    tokenizer=tokenizer,
                    seen=seen,
                    think_open=think_open,
                    think_close=think_close,
                    max_scan_multiplier=scan_mult,
                )
                st["resolved"] = resolved_tag
                all_rows.extend(rows)
                stats.append(st)
                bucket_kept[bucket] = bucket_kept.get(bucket, 0) + len(rows)
                available_by_bucket.setdefault(bucket, []).append((spec, it))
                print(
                    f"[build_agent_stage3] [{bucket}] {name} ({resolved_tag}): kept {st['kept']}/{target_n} "
                    f"(scanned={st['scanned']}, dropped_len={st['dropped_len']}, invalid={st['dropped_invalid']})",
                    flush=True,
                )
            except Exception as exc:
                stats.append({"source": name, "bucket": bucket, "target": target_n, "kept": 0, "error": str(exc)})
                print(f"[build_agent_stage3] warning: skipped {name}: {exc}", flush=True)

        for bucket, b_target in bucket_targets.items():
            b_shortfall = b_target - bucket_kept.get(bucket, 0)
            pool = available_by_bucket.get(bucket, [])
            if b_shortfall > 0 and pool:
                per_src = max(1, (b_shortfall + len(pool) - 1) // len(pool))
                for spec, it in pool:
                    if b_shortfall <= 0:
                        break
                    take = min(per_src, b_shortfall)
                    extra_rows, _ = collect_stage3_iterable(
                        spec["name"],
                        it,
                        target_n=take,
                        max_seq_len=max_seq_len,
                        bucket=bucket,
                        tokenizer=tokenizer,
                        seen=seen,
                        think_open=think_open,
                        think_close=think_close,
                        max_scan_multiplier=int(spec.get("max_scan_multiplier", 15)),
                    )
                    all_rows.extend(extra_rows)
                    bucket_kept[bucket] = bucket_kept.get(bucket, 0) + len(extra_rows)
                    b_shortfall -= len(extra_rows)
                    stats.append({
                        "source": f"{spec['name']}_bucket_backfill",
                        "bucket": bucket,
                        "kept": len(extra_rows),
                        "target": take,
                    })

        all_available = [item for items in available_by_bucket.values() for item in items]
        shortfall = hf_budget_total - len(all_rows)
        if shortfall > 0 and all_available:
            per_src = max(1, (shortfall + len(all_available) - 1) // len(all_available))
            for spec, it in all_available:
                if shortfall <= 0:
                    break
                take = min(per_src, shortfall)
                extra_rows, _ = collect_stage3_iterable(
                    spec["name"],
                    it,
                    target_n=take,
                    max_seq_len=max_seq_len,
                    bucket=spec["bucket"],
                    tokenizer=tokenizer,
                    seen=seen,
                    think_open=think_open,
                    think_close=think_close,
                    max_scan_multiplier=int(spec.get("max_scan_multiplier", 15)),
                )
                all_rows.extend(extra_rows)
                shortfall -= len(extra_rows)
                stats.append({
                    "source": f"{spec['name']}_global_backfill",
                    "bucket": spec["bucket"],
                    "kept": len(extra_rows),
                    "target": take,
                })

    custom_loaded = load_custom_traces(custom_traces, think_open=think_open, think_close=think_close)
    custom_kept = []
    for msgs in custom_loaded:
        if _raw_char_len(msgs) <= max_seq_len * 6 and estimate_token_length(msgs, tokenizer=tokenizer) <= max_seq_len:
            fp = _sample_fingerprint(msgs)
            if fp not in seen:
                seen.add(fp)
                custom_kept.append({"source": "custom_harness_traces", "bucket": "agentic_replay", "messages": msgs})
    if custom_kept:
        all_rows.extend(custom_kept)
        stats.append({"source": "custom_harness_traces", "bucket": "agentic_replay", "kept": len(custom_kept)})

    remaining = max(local_target - len(custom_kept), total - len(all_rows))
    if remaining > 0:
        cal_raw = generate_stage3_calibration_samples(
            remaining * 3, seed=seed, think_open=think_open, think_close=think_close
        )
        cal_kept = []
        for bucket, msgs in cal_raw:
            if len(cal_kept) >= remaining:
                break
            if estimate_token_length(msgs, tokenizer=tokenizer) <= max_seq_len:
                cal_kept.append({"source": "stage3_calibration", "bucket": bucket, "messages": msgs})
        all_rows.extend(cal_kept)
        stats.append({"source": "stage3_calibration", "bucket": "mixed", "target": remaining, "kept": len(cal_kept)})

    rng = random.Random(seed)
    rng.shuffle(all_rows)
    if len(all_rows) > total:
        all_rows = all_rows[:total]

    val_n = max(1, int(round(len(all_rows) * val_ratio))) if len(all_rows) > 1 else 0
    val_rows = all_rows[:val_n]
    train_rows = all_rows[val_n:]

    train_path = out_path / "train.jsonl"
    val_path = out_path / "val.jsonl"
    manifest_path = out_path / "manifest.json"

    with open(train_path, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    final_bucket_counts = {}
    for r in all_rows:
        b = r.get("bucket", "unknown")
        final_bucket_counts[b] = final_bucket_counts.get(b, 0) + 1
    denom = max(len(all_rows), 1)
    final_bucket_ratios = {k: round(v / denom, 4) for k, v in sorted(final_bucket_counts.items())}

    manifest = {
        "stage": 3,
        "total": len(all_rows),
        "train": len(train_rows),
        "val": len(val_rows),
        "max_seq_len": max_seq_len,
        "think_style": think_style,
        "offline": bool(offline),
        "seed": seed,
        "held_out_eval_excluded": sorted(HELD_OUT_EVAL_REPOS),
        "bucket_counts": final_bucket_counts,
        "bucket_ratios": final_bucket_ratios,
        "sources": stats,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(
        f"[build_agent_stage3] done: train={len(train_rows)} val={len(val_rows)} "
        f"buckets={final_bucket_ratios} -> {out_path}",
        flush=True,
    )
    return manifest


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="data/agent_stage3_60k")
    p.add_argument("--tier", choices=sorted(STAGE3_TIER_TOTALS.keys()), default="deep")
    p.add_argument("--total", type=int, default=0)
    p.add_argument("--val-ratio", type=float, default=0.04)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--custom-traces", nargs="*", default=None)
    p.add_argument("--seed", type=int, default=303)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    p.add_argument("--think-style", choices=["qwen3", "atomic"], default="qwen3")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    total = args.total if args.total > 0 else STAGE3_TIER_TOTALS[args.tier]
    build_stage3_dataset(
        out_dir=args.out_dir,
        total=total,
        val_ratio=args.val_ratio,
        max_seq_len=args.max_seq_len,
        tokenizer_path=args.tokenizer,
        custom_traces=args.custom_traces,
        seed=args.seed,
        offline=args.offline,
        hf_token=args.hf_token,
        think_style=args.think_style,
    )


if __name__ == "__main__":
    main()
