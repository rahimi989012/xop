import argparse
import json

from .agent import CodingAgent
from .approval import ApprovalManager, PermissionPolicy
from .models import FakeProvider, LocalGPTProvider
from .sandbox import get_sandbox
from .skills import SkillLoader


def main():
    parser = argparse.ArgumentParser(prog="myagent")
    parser.add_argument("task")
    parser.add_argument("workspace", nargs="?", default=".")
    parser.add_argument("--sandbox", action="store_true", help="use Docker if available, else resource limits")
    parser.add_argument("--approve-all", action="store_true", help="auto-approve risky commands (no prompts)")
    parser.add_argument("--skills-dir", default="skills")
    parser.add_argument("--persist", action="store_true", help="checkpoint task state after every step")
    parser.add_argument("--checkpoint", help="path to a gptpkg model checkpoint (.pt or .safetensors)")
    parser.add_argument("--tokenizer", help="path to the tokenizer .model file (default: sp.model next to the checkpoint)")
    parser.add_argument("--draft-checkpoint", help="optional smaller draft model checkpoint for speculative decoding")
    parser.add_argument("--quantized", action="store_true", help="checkpoint is an INT8-quantized model (save_quantized)")
    parser.add_argument("--offload", action="store_true", help="layer-wise offload weights to pinned CPU RAM with GPU prefetch")
    parser.add_argument("--prefetch-depth", type=int, default=1, help="layers to prefetch ahead during offload")
    parser.add_argument("--expert-offload", action="store_true", help="offload MoE experts to CPU RAM, router-aware (MoE models only)")
    parser.add_argument("--nvme-dir", help="export weights to this directory and serve via NVMe->RAM->GPU tiering")
    parser.add_argument("--no-prefix-cache", action="store_true", help="disable paged prefix KV caching")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--fake", action="store_true", help="use a scripted fake model instead of a real one")
    args = parser.parse_args()

    if not args.checkpoint and not args.fake:
        parser.error("specify --checkpoint to run a local gptpkg model, or --fake for the scripted demo model")

    if args.fake:
        model = FakeProvider([
            "1. inspect the workspace\n2. do the task\n3. verify\n4. finish",
            json.dumps({"type": "final", "content": "scripted fake model: no real decisions were made"}),
        ])
    else:
        model = LocalGPTProvider(
            args.checkpoint,
            tokenizer_model_path=args.tokenizer,
            draft_checkpoint_path=args.draft_checkpoint,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            quantized=args.quantized,
            offload=args.offload,
            prefetch_depth=args.prefetch_depth,
            use_prefix_cache=not args.no_prefix_cache,
            expert_offload=args.expert_offload,
            nvme_dir=args.nvme_dir,
        )

    sandbox = get_sandbox() if args.sandbox else None
    handler = (lambda action, reason: True) if args.approve_all else None
    approval = ApprovalManager(policy=PermissionPolicy(), handler=handler)
    skill_loader = SkillLoader(args.skills_dir)

    agent = CodingAgent(
        workspace=args.workspace,
        model=model,
        sandbox=sandbox,
        approval=approval,
        skill_loader=skill_loader,
        persist_tasks=args.persist,
    )

    state = None
    for event in agent.run_stream(args.task):
        if event["type"] == "done":
            state = event["state"]
        else:
            print(event)

    print("status:", state.status)
    print("answer:", state.final_answer)
    print("files changed:", state.files_changed)
    print("iterations:", state.current_step + 1)
    print("task id:", state.task_id)


if __name__ == "__main__":
    main()
