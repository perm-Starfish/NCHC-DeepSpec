from __future__ import annotations
import argparse
import json
import torch
from transformers import AutoConfig, AutoTokenizer
from deepspec.eval.base_evaluator import LITELLM_GROUPS, audit_litellm_prompts
from deepspec.eval.dspark import Gemma4DSparkEvaluator, Qwen3DSparkEvaluator
from deepspec.eval.eagle3 import Gemma4Eagle3Evaluator, Qwen3Eagle3Evaluator
from deepspec.utils import CustomJSONEncoder

EVALUATORS = {
    "Qwen3DSparkModel": Qwen3DSparkEvaluator,
    "Gemma4DSparkModel": Gemma4DSparkEvaluator,
    "Qwen3Eagle3Model": Qwen3Eagle3Evaluator,
    "Gemma4Eagle3Model": Gemma4Eagle3Evaluator,
    "Eagle3DraftModel": Qwen3Eagle3Evaluator,
}

TASKS = [
    ("gsm8k", 500),
    ("math500", 500),
    ("aime25",30),
    ("humaneval", 164),
    ("mbpp", 256),
    ("livecodebench", 500),
    ("mt-bench", 80),
    ("alpaca", 500),
    ("arena-hard-v2", 500),
]

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_name_or_path", type=str, required=True)
    parser.add_argument("--draft_name_or_path", type=str, default=None)
    parser.add_argument("--eval-data-path", type=str, default=None)
    parser.add_argument("--eval-eligibility-manifest", type=str, default=None,
                        help="V2 clean evaluation manifest produced by validate_gemma4_v2.py.")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Maximum LiteLLM samples per selected group (default: 32).")
    parser.add_argument("--eval-groups", nargs="+", choices=LITELLM_GROUPS, default=None,
                        help="Evaluate selected groups separately; omit for an overall result.")
    parser.add_argument("--max-input-tokens", type=int, default=16384,
                        help="Reject over-limit LiteLLM prompts; never truncate silently.")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--audit-prompts", action="store_true",
                        help="Tokenize LiteLLM prompts on CPU without loading model weights.")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.0,
        help=("Confidence-head early-stop threshold. Confidence calibration metrics are collected only when this is 0.0."),
    )
    parser.add_argument("--tensorboard-dir", type=str, default=None)
    parser.add_argument("--step", type=int, default=None,help=("step for tensorboard logging"),)
    parser.add_argument("--seed", type=int, default=980406)
    parser.add_argument(
    "--tasks",
    nargs="+",
    choices=[name for name, _ in TASKS],
    default=None,
    help="Tasks to evaluate. Default: all tasks.",
)
    args = parser.parse_args()
    selected_tasks = args.tasks
    if not args.audit_prompts and not args.draft_name_or_path:
        parser.error("--draft_name_or_path is required unless --audit-prompts is used.")
    if args.eval_data_path is not None:
        if selected_tasks is not None:
            parser.error("--tasks and --eval-data-path are mutually exclusive.")
        if args.max_samples is None:
            args.max_samples = 32
        if args.max_samples < 1 or args.max_input_tokens < 1:
            parser.error("LiteLLM sample and input token limits must be positive.")
        names = ([f"litellm_{group}" for group in dict.fromkeys(args.eval_groups)]
                 if args.eval_groups else ["litellm"])
        args.tasks = [(name, args.max_samples) for name in names]
        return args
    if args.audit_prompts or args.eval_groups or args.max_samples is not None or args.enable_thinking:
        parser.error("LiteLLM-specific arguments require --eval-data-path.")
    if selected_tasks is None:
        args.tasks = list(TASKS)
    else:
        task_limits = dict(TASKS)
        args.tasks = [
            (task_name, task_limits[task_name])
            for task_name in selected_tasks
        ]

    return args


def main(local_rank: int, args):
    if local_rank == 0:
        print(json.dumps(args, indent=4, cls=CustomJSONEncoder), flush=True)
    draft_config = AutoConfig.from_pretrained(args.draft_name_or_path)
    evaluator_cls = EVALUATORS[draft_config.architectures[0]]
    evaluator = evaluator_cls(local_rank, args)
    evaluator.evaluate()
    evaluator.clean_up()

if __name__ == "__main__":
    args = parse_args()
    if args.audit_prompts:
        tokenizer = AutoTokenizer.from_pretrained(args.target_name_or_path)
        audit_litellm_prompts(args, tokenizer)
        raise SystemExit(0)
    torch.multiprocessing.spawn(
        main,
        args=(args,),
        nprocs=torch.cuda.device_count(),
    )
