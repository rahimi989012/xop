import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myagent.approval import classify, PermissionPolicy, ApprovalManager
from myagent.tools import TerminalTool, GitTool


def test_classify_levels():
    assert classify("sudo rm important_file") == "HIGH_RISK"
    assert classify("git push origin main") == "HIGH_RISK"
    assert classify("rm old_notes.txt") == "MEDIUM_RISK"
    assert classify("git commit -m 'wip'") == "LOW_RISK"
    assert classify("echo hello") == "SAFE"


def test_policy_needs_approval_respects_config():
    policy = PermissionPolicy(require_approval_for=("HIGH_RISK",))
    assert policy.needs_approval("sudo something") is True
    assert policy.needs_approval("rm thing") is False
    permissive = PermissionPolicy(require_approval_for=())
    assert permissive.needs_approval("sudo something") is False


def test_approval_manager_logs_decisions():
    mgr = ApprovalManager(handler=lambda action, reason: "push" in action)
    assert mgr.request("git push: x") is True
    assert mgr.request("rm: y") is False
    assert len(mgr.log) == 2
    assert mgr.log[0]["approved"] is True


def test_terminal_tool_denied_command_does_not_run():
    tmp = Path(tempfile.mkdtemp())
    try:
        mgr = ApprovalManager(handler=lambda action, reason: False)
        tool = TerminalTool(tmp, approval=mgr)
        result = tool.execute("rm -rf somefile_that_would_prove_it_ran")
        assert result["status"] == "denied"
        assert len(mgr.log) == 1
    finally:
        shutil.rmtree(tmp)


def test_terminal_tool_approved_command_runs():
    tmp = Path(tempfile.mkdtemp())
    try:
        mgr = ApprovalManager(handler=lambda action, reason: True)
        tool = TerminalTool(tmp, approval=mgr)
        result = tool.execute("rm -f nonexistent_but_command_runs.txt")
        assert result["exit_code"] == 0
        assert len(mgr.log) == 1
        assert mgr.log[0]["approved"] is True
    finally:
        shutil.rmtree(tmp)


def test_git_push_blocked_without_approval_manager():
    tmp = Path(tempfile.mkdtemp())
    try:
        subprocess.run(["git", "init"], cwd=tmp, capture_output=True)
        tool = GitTool(tmp)
        result = tool.execute("push origin main")
        assert result["status"] == "blocked"
    finally:
        shutil.rmtree(tmp)


def test_git_push_denied_by_approval_manager():
    tmp = Path(tempfile.mkdtemp())
    try:
        subprocess.run(["git", "init"], cwd=tmp, capture_output=True)
        mgr = ApprovalManager(handler=lambda action, reason: False)
        tool = GitTool(tmp, approval=mgr)
        result = tool.execute("push origin main")
        assert result["status"] == "denied"
        assert len(mgr.log) == 1
    finally:
        shutil.rmtree(tmp)


def test_git_force_push_always_blocked_even_with_approval():
    tmp = Path(tempfile.mkdtemp())
    try:
        subprocess.run(["git", "init"], cwd=tmp, capture_output=True)
        mgr = ApprovalManager(handler=lambda action, reason: True)
        tool = GitTool(tmp, approval=mgr)
        result = tool.execute("push --force origin main")
        assert result["status"] == "blocked"
        assert len(mgr.log) == 0
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    test_classify_levels()
    test_policy_needs_approval_respects_config()
    test_approval_manager_logs_decisions()
    test_terminal_tool_denied_command_does_not_run()
    test_terminal_tool_approved_command_runs()
    test_git_push_blocked_without_approval_manager()
    test_git_push_denied_by_approval_manager()
    test_git_force_push_always_blocked_even_with_approval()
    print("all tests passed")
