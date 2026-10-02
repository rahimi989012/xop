import re

RISK_PATTERNS = [
    (re.compile(r"\bsudo\b"), "HIGH_RISK"),
    (re.compile(r"git\s+push"), "HIGH_RISK"),
    (re.compile(r"\brm\b"), "MEDIUM_RISK"),
    (re.compile(r"\bcurl\b|\bwget\b"), "MEDIUM_RISK"),
    (re.compile(r"\bchmod\b|\bchown\b"), "MEDIUM_RISK"),
    (re.compile(r"git\s+commit"), "LOW_RISK"),
    (re.compile(r"pip\s+install|npm\s+install"), "LOW_RISK"),
]


def classify(command):
    for pattern, level in RISK_PATTERNS:
        if pattern.search(command):
            return level
    return "SAFE"


class PermissionPolicy:
    def __init__(
        self, allow_read=True, allow_write=True, allow_terminal=True, allow_network=True,
        allow_git_commit=True, allow_git_push=False, require_approval_for=("HIGH_RISK", "MEDIUM_RISK"),
    ):
        self.allow_read = allow_read
        self.allow_write = allow_write
        self.allow_terminal = allow_terminal
        self.allow_network = allow_network
        self.allow_git_commit = allow_git_commit
        self.allow_git_push = allow_git_push
        self.require_approval_for = set(require_approval_for)

    def needs_approval(self, command):
        return classify(command) in self.require_approval_for


class ApprovalManager:
    def __init__(self, policy=None, handler=None):
        self.policy = policy or PermissionPolicy()
        self.handler = handler or self.cli_handler
        self.log = []

    def cli_handler(self, action, reason):
        answer = input(f"[approval needed] {action}\nreason: {reason}\napprove? [y/N] ")
        return answer.strip().lower() == "y"

    def request(self, action, reason=""):
        approved = self.handler(action, reason)
        self.log.append({"action": action, "reason": reason, "approved": approved})
        return approved
