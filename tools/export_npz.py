"""Export PyTorch ``.pt`` checkpoints to torch-free ``.npz`` files.

Usage examples::

    # Export a single checkpoint and verify parity against PyTorch:
    uv run --group train python tools/export_npz.py \\
        --input runs/innov_exp/F1_actcond_h512_40m__1__1797328958/agent.pt \\
        --output packaging/bundle/models/master.npz

    # Half-precision weights (smaller installer) with parity verification:
    uv run --group train python tools/export_npz.py \\
        --input runs/w2m_ctl__11__1790516900/agent.pt \\
        --output packaging/bundle/models/w2m_ctl.npz --fp16
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from seven523.game import Game
from seven523.npnet import (
    NumpyNeuralPolicy,
    export_checkpoint,
    load_np_agent,
    quantize_npz,
)
from seven523.rules import DEFAULT_RULES


def verify_parity(
    pt_path: Path,
    npz_path: Path,
    *,
    num_states: int = 32,
    fp16: bool = False,
    int8: bool = False,
) -> tuple[float, float, int]:
    """Compare PyTorch vs NumPy outputs over real game states.

    Returns ``(max_logit_diff, max_value_diff, action_mismatches)``.
    """
    import numpy as np
    import torch

    from seven523.env import encode_observation
    from seven523.networks import NeuralPolicy, load_agent, load_any_agent
    from seven523.universal import rules_for_table
    from seven523.universal_net import is_universal_checkpoint

    if is_universal_checkpoint(pt_path):
        pt_agent, _ = load_any_agent(pt_path, device="cpu")
        pt_agent.eval()
        np_agent, _ = load_np_agent(npz_path)

        rng = random.Random(523)
        max_logit_diff = 0.0
        max_value_diff = 0.0
        mismatches = 0
        seen = 0
        tables = [(2, 7), (3, 7), (4, 7), (5, 7), (2, 12)]
        per_table = max(2, (num_states + len(tables) - 1) // len(tables))

        for n, h in tables:
            rules = rules_for_table(n, h)
            pt_policy = NeuralPolicy(pt_agent, rules, device="cpu")
            np_policy = NumpyNeuralPolicy(np_agent, rules)
            game = Game(rules)
            table_seen = 0
            while table_seen < per_table:
                state = game.new(random.Random(rng.randrange(1 << 32)))
                steps = 0
                while not state.done and table_seen < per_table and steps < 25:
                    view = game.view(state, state.current)
                    pt_val, _ = pt_policy.value_and_outcome(view)
                    np_val, _ = np_policy.value_and_outcome(view)
                    max_value_diff = max(max_value_diff, abs(pt_val - np_val))
                    pt_act = pt_policy.act(view)
                    np_act = np_policy.act(view)
                    if pt_act != np_act:
                        mismatches += 1
                    seen += 1
                    table_seen += 1
                    state, _ = game.step(state, pt_act[0], suit=pt_act[1])
                    steps += 1

        tol = 8e-2 if int8 else (5e-2 if fp16 else 1e-4)
        if max_value_diff > tol:
            raise RuntimeError(
                f"universal parity check failed: max_value_diff={max_value_diff:.3e} (tol={tol:.1e})"
            )
        return max_logit_diff, max_value_diff, mismatches

    pt_agent, _ = load_agent(pt_path, device="cpu")
    pt_agent.eval()
    np_agent, _ = load_np_agent(npz_path)

    pt_policy = NeuralPolicy(pt_agent, DEFAULT_RULES, device="cpu")
    np_policy = NumpyNeuralPolicy(np_agent, DEFAULT_RULES)

    rng = random.Random(523)
    max_logit_diff = 0.0
    max_value_diff = 0.0
    mismatches = 0
    seen = 0

    while seen < num_states:
        game = Game(DEFAULT_RULES)
        state = game.new(random.Random(rng.randrange(1 << 32)))
        steps = 0
        while not state.done and seen < num_states and steps < 60:
            view = game.view(state, state.current)
            obs = np.asarray(
                encode_observation(view, DEFAULT_RULES), dtype=np.float32
            )[None, :]
            if pt_agent.seq_len == 0 and pt_agent.event_len == 0:
                with torch.inference_mode():
                    pt_logits = pt_agent.policy_logits(torch.from_numpy(obs)).numpy()
                np_logits = np_agent.policy_logits(obs)
                max_logit_diff = max(
                    max_logit_diff, float(np.max(np.abs(pt_logits - np_logits)))
                )
            pt_val, pt_out = pt_policy.value_and_outcome(view)
            np_val, np_out = np_policy.value_and_outcome(view)
            max_value_diff = max(max_value_diff, abs(pt_val - np_val))
            if pt_out is not None and np_out is not None:
                max_value_diff = max(max_value_diff, abs(pt_out - np_out))

            pt_act = pt_policy.act(view)
            np_act = np_policy.act(view)
            if pt_act != np_act:
                mismatches += 1
            seen += 1
            state, _ = game.step(state, pt_act[0], suit=pt_act[1])
            steps += 1

    tol = 8e-2 if int8 else (5e-2 if fp16 else 1e-4)
    if (not int8 and max_logit_diff > tol) or max_value_diff > tol:
        raise RuntimeError(
            f"parity check failed: max_logit_diff={max_logit_diff:.3e}, "
            f"max_value_diff={max_value_diff:.3e} (tol={tol:.1e})"
        )
    return max_logit_diff, max_value_diff, mismatches


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="export_npz",
        description="Convert a PyTorch 7g523 .pt checkpoint into a torch-free .npz file.",
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="Source .pt file")
    parser.add_argument(
        "--output", "-o", type=Path, required=True, help="Destination .npz file"
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Store 2D weight matrices in float16 (roughly halves file size)",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Store 2D weight matrices with symmetric per-row Int8 quantization (~2x smaller than fp16)",
    )
    parser.add_argument(
        "--uncompressed",
        action="store_true",
        help="Write uncompressed ZIP_STORED .npz (recommended for Inno Setup solid LZMA2 / outer zip)",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip PyTorch vs NumPy numerical parity verification",
    )
    parser.add_argument(
        "--verify-states",
        type=int,
        default=32,
        help="Number of game states for parity verification (default 32)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.input.is_file():
        print(f"export_npz: input not found: {args.input}", file=sys.stderr)
        return 1
    if args.fp16 and args.int8:
        print("export_npz: --fp16 and --int8 are mutually exclusive", file=sys.stderr)
        return 2
    src_kb = args.input.stat().st_size / 1024.0
    if args.input.suffix.lower() == ".npz":
        out = quantize_npz(
            args.input,
            args.output,
            int8=bool(args.int8 or not args.fp16),
            compressed=not args.uncompressed,
        )
        dst_kb = out.stat().st_size / 1024.0
        print(
            f"[export_npz] repacked {args.input} ({src_kb:.1f} KiB) -> {out} ({dst_kb:.1f} KiB)"
        )
        return 0
    out = export_checkpoint(
        args.input,
        args.output,
        fp16=args.fp16,
        int8=args.int8,
        compressed=not args.uncompressed,
    )
    dst_kb = out.stat().st_size / 1024.0
    print(
        f"[export_npz] {args.input} ({src_kb:.1f} KiB) -> {out} ({dst_kb:.1f} KiB)"
    )
    if not args.no_verify:
        max_l, max_v, mm = verify_parity(
            args.input,
            out,
            num_states=args.verify_states,
            fp16=args.fp16,
            int8=args.int8,
        )
        print(
            f"[export_npz] parity ok ({args.verify_states} states): "
            f"max_logit_diff={max_l:.2e}, max_value_diff={max_v:.2e}, "
            f"action_mismatches={mm}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
