import os
import json
from types import SimpleNamespace

import torch
from transformers import AutoConfig

from eval import EVALUATORS
from deepspec.data.parser import encode_litellm_eval_prompt
from deepspec.eval.base_evaluator import resolve_stop_token_ids


@torch.inference_mode()
def main(local_rank):

    args = SimpleNamespace(
        target_name_or_path=os.environ["TARGET_MODEL"],
        draft_name_or_path=os.environ["DRAFT_MODEL"],
        max_new_tokens=64,
        temperature=0.0,
        confidence_threshold=0.0,
        tensorboard_dir=None,
        step=None,
        seed=980406,
        tasks=[],
    )

    config = AutoConfig.from_pretrained(
        args.draft_name_or_path
    )

    evaluator = EVALUATORS[
        config.architectures[0]
    ](local_rank, args)

    # Disable calibration recording for this test.
    if hasattr(evaluator, "confidence_head_recorder"):
        evaluator.confidence_head_recorder = None

    try:
        with open(os.environ["PILOT_JSONL"]) as f:
            rows = [
                json.loads(line)
                for line in f if line.strip()
            ]

        stop_ids = resolve_stop_token_ids(
            evaluator.target_model,
            evaluator.tokenizer,
        )

        passed = 0
        tested = 0

        # Two samples from each group.
        for idx in [0, 3, 8, 14, 16, 20, 24, 26]:

            row = rows[idx]

            input_ids = encode_litellm_eval_prompt(
                row,
                evaluator.tokenizer,
                enable_thinking=False,
            ).to(evaluator.device)

            prompt_len = input_ids.shape[1]

            baseline = evaluator.target_model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=stop_ids,
                pad_token_id=evaluator.tokenizer.pad_token_id,
            )

            baseline_ids = baseline[
                0, prompt_len:
            ].tolist()

            speculative = evaluator.generate_one_sample(
                input_ids=input_ids,
                stop_token_ids=stop_ids,
            )

            spec_ids = speculative.output_ids[
                0, prompt_len:
            ].tolist()

            common = 0

            for a, b in zip(baseline_ids, spec_ids):
                if a != b:
                    break
                common += 1

            match = baseline_ids == spec_ids

            tested += 1
            passed += int(match)

            print(
                f"Record {idx+1:02d} | "
                f"{row['group']:16s} | "
                f"prompt={prompt_len:5d} | "
                f"baseline={len(baseline_ids):3d} | "
                f"spec={len(spec_ids):3d} | "
                f"common={common:3d} | "
                f"{'MATCH' if match else 'DIFF'}",
                flush=True,
            )

            if not match:
                print(
                    f"  First mismatch position: {common}",
                    flush=True,
                )

        print(f"CONSISTENCY: {passed}/{tested}")

    finally:
        evaluator.clean_up()


if __name__ == "__main__":
    torch.multiprocessing.spawn(
        main,
        nprocs=1,
    )
