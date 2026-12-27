"""Hybrid Wait+512 chunked generation with independent M1–M5 stagnation detectors."""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer
from tqdm import tqdm
from vllm import LLM, SamplingParams

from utils.exit_guards import (
    close_unbalanced_boxed_tail,
    compute_af_budget,
    compute_answer_budget,
    has_complete_boxed,
)
from proposed_method.calibration import decide_corridor_exit
from proposed_method.detectors import (
    DEFAULT_M3_OSC_HARD_STOP,
    DEFAULT_M3_OSC_NUDGE_STR,
    DEFAULT_M3_REP_CONF_MIN,
    DEFAULT_M3_REP_CONFIRM_STR,
    DEFAULT_M3_REP_EXTEND,
    OSCILLATION_WEIGHT,
    REPETITION_WEIGHT,
    TECD_ALPHA,
    TECD_DELTA_MIN,
    TECD_GAMMA,
    TECD_M_STAG,
    TECD_T_MIN,
    TECD_TAU_VOL,
    TECD_W_MAX,
    PACE_CONF_HIGH,
    PACE_CONF_LOW,
    PACE_DELTA_C,
    PACE_T_MIN,
    PACE_W_MAX,
    combine_weights,
    leaky_accum,
    compute_bottom_penalized_confidence,
    compute_drift_weight,
    compute_novelty_weight,
    compute_trial_stagnation,
    compute_tecd_information_value,
    compute_think_volatility,
    compute_verbatim_loop_weight,
    compute_probe_geomean,
    decide_m3_osc_action,
    decide_pace_exit,
    decide_pace_opt_exit,
    decide_tecd_exit,
    extract_token_prob_entries,
    format_m3_osc_nudge,
    format_m3_rep_confirm,
    probe_confidence_is_weak,
    repetition_lock_followed_switch,
    normalize_trial_answer,
    pace_opt_confirmed,
    pace_opt_progressed,
    pace_progressed,
    summarize_token_prob_entries,
    update_pace_budget,
    update_tecd_divergence,
)
from proposed_method.run_io import (
    ACTIVE_DETECTORS,
    BASELINE_MODES,
    Checkpoint,
    MODES,
    SYSTEM_PROMPT,
    TOKEN_PROBS_MODES,
    apply_conformal_file,
    build_metadata,
    dumps_token_probs,
    load_questions,
    needs_logprobs,
    needs_probe,
    needs_think_logprobs,
    open_run,
    uses_crc,
)


def parse_args():
    p = argparse.ArgumentParser(description="Standalone stagnation-controlled generation.")
    p.add_argument("--mode", type=str, required=True, choices=[m for m in MODES if m not in BASELINE_MODES])
    p.add_argument("--model_name_or_path", type=str, default="./Qwen3-1.7B")
    p.add_argument("--dataset_dir", type=str, default="./data")
    p.add_argument("--dataset", type=str, default="gsm8k")
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--num_samples", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--max-model-len", type=int, default=None, dest="model_context_len")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--enable_prefix_caching", type=int, default=1)
    p.add_argument("--enforce_eager", type=int, default=1)
    p.add_argument("--max_generated_tokens", "--max-len", type=int, default=16000, dest="max_len")
    p.add_argument("--think_ratio", type=float, default=0.9)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--output_path", type=str, default="./proposed_method/outputs")
    p.add_argument("--af", type=int, default=1)
    p.add_argument("--af_reserve_tokens", type=int, default=64)
    p.add_argument("--af_max_tokens", type=int, default=32)
    p.add_argument("--max_judge_steps", type=int, default=10)
    p.add_argument("--block_tokens", type=int, default=512)
    p.add_argument("--prob_check_max_tokens", type=int, default=20)
    p.add_argument("--continue_str", type=str, default="Wait")
    p.add_argument("--ngram_n", type=int, default=15)
    p.add_argument("--ngram_overlap_thr", type=float, default=0.60)
    p.add_argument("--loop_cycles_stop", type=int, default=2)
    p.add_argument(
        "--m1_action",
        type=str,
        default="direct_af",
        choices=["direct_af", "nudge_then_af"],
    )
    p.add_argument(
        "--m1_nudge_str",
        type=str,
        default="\nStop circular thinking. Think differently.\n",
    )
    p.add_argument("--oscillation_hits_stop", type=int, default=2)
    p.add_argument("--repetition_hits_stop", type=int, default=3)
    p.add_argument("--m3_min_think_tokens", type=int, default=512)
    p.add_argument("--oscillation_weight", type=float, default=OSCILLATION_WEIGHT)
    p.add_argument("--repetition_weight", type=float, default=REPETITION_WEIGHT)
    p.add_argument("--m3_osc_nudge_str", type=str, default=DEFAULT_M3_OSC_NUDGE_STR)
    p.add_argument("--m3_rep_confirm_str", type=str, default=DEFAULT_M3_REP_CONFIRM_STR)
    p.add_argument("--m3_rep_extend", type=int, default=DEFAULT_M3_REP_EXTEND)
    p.add_argument("--m3_rep_conf_min", type=float, default=DEFAULT_M3_REP_CONF_MIN)
    p.add_argument("--m3_osc_hard_stop", type=int, default=DEFAULT_M3_OSC_HARD_STOP)
    p.add_argument(
        "--dump_token_probs",
        type=int,
        default=None,
        help="Write token_probs.jsonl with per-token logprob/prob (default 1 for m3/m3_osc_action).",
    )
    p.add_argument("--conformal_config", type=str, default="")
    p.add_argument("--lambda_plus", type=float, default=None)
    p.add_argument("--lambda_low", type=float, default=None)
    p.add_argument("--w_ref", type=float, default=None)
    p.add_argument("--leaky_lambda", type=float, default=0.20)
    p.add_argument("--beta", type=float, default=None)
    p.add_argument("--tecd_alpha", type=float, default=TECD_ALPHA)
    p.add_argument("--tecd_gamma", type=float, default=TECD_GAMMA)
    p.add_argument("--tecd_delta_min", type=float, default=TECD_DELTA_MIN)
    p.add_argument("--tecd_t_min", type=int, default=TECD_T_MIN)
    p.add_argument("--tecd_w_max", type=float, default=TECD_W_MAX)
    p.add_argument("--tecd_m_stag", type=int, default=TECD_M_STAG)
    p.add_argument("--tecd_tau_vol", type=float, default=TECD_TAU_VOL)
    p.add_argument("--tecd_b_max", type=int, default=None)
    p.add_argument("--tecd_atp_cues", type=str, default="Wait,Alternatively")
    p.add_argument("--pace_conf_low", type=float, default=PACE_CONF_LOW)
    p.add_argument("--pace_conf_high", type=float, default=PACE_CONF_HIGH)
    p.add_argument("--pace_t_min", type=int, default=PACE_T_MIN)
    p.add_argument("--pace_w_max", type=float, default=PACE_W_MAX)
    p.add_argument("--pace_delta_c", type=float, default=PACE_DELTA_C)
    p.add_argument("--record_traces", type=int, default=0)
    return p.parse_args()


def ntok(tokenizer, text):
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def empty_flags():
    return {
        "too_long": 0,
        "rep_end": 0,
        "high_prob": 0,
        "low_fold": 0,
        "regular_end": 0,
        "af_triggered": 0,
        "verbatim_loop_exit": 0,
        "novelty_exit": 0,
        "oscillation_exit": 0,
        "repetition_exit": 0,
        "stagnation_fold": 0,
        "tecd_churning_exit": 0,
        "tecd_loop_collapse_exit": 0,
        "tecd_budget_cap": 0,
        "pace_commit_exit": 0,
        "pace_stall_exit": 0,
    }


def apply_exit_flag(state, reason):
    mapping = {
        "verbatim_loop_exit": "verbatim_loop_exit",
        "novelty_exit": "novelty_exit",
        "oscillation_exit": "oscillation_exit",
        "repetition_exit": "repetition_exit",
        "high_prob": "high_prob",
        "stagnation_fold": "stagnation_fold",
        "low_fold": "stagnation_fold",
        "tecd_churning_exit": "tecd_churning_exit",
        "tecd_loop_collapse_exit": "tecd_loop_collapse_exit",
        "tecd_budget_cap": "tecd_budget_cap",
        "pace_commit_exit": "pace_commit_exit",
        "pace_stall_exit": "pace_stall_exit",
        "too_long": "too_long",
        "regular_end": "regular_end",
    }
    key = mapping.get(reason)
    if key:
        state[key] = 1
        if key == "stagnation_fold":
            state["low_fold"] = 1
        elif key == "tecd_budget_cap":
            state["too_long"] = 1


def build_output_dict(state, response_text, record_traces):
    out = {
        "question": state["question_data"]["problem"],
        "generated_responses": [response_text],
        "gold_answer": state["question_data"].get("answer"),
        "split": state.get("split"),
        "mode": state.get("mode"),
        "thinking_steps": state["thinking_steps"],
        "probe_tokens": state["probe_tokens"],
        "thinking_tokens": state["thinking_tokens"],
        "answer_tokens": state["answer_tokens"],
        "total_tokens": state["thinking_tokens"] + state["answer_tokens"] + state["probe_tokens"],
        "W_k": state["W_k"],
        "W_k_components": dict(state["W_k_components"]),
        "consecutive_loop_cycles": state["consecutive_loop_cycles"],
        "m1_nudges": state["m1_nudges"],
        "oscillation_hits": state["oscillation_hits"],
        "repetition_hits": state["repetition_hits"],
        "trial_answers": list(state["trial_answers"]),
        "index": state["question_index"],
    }
    out.update({k: state[k] for k in empty_flags()})
    if state.get("trial_answer_probs") is not None:
        out["trial_answer_probs"] = list(state["trial_answer_probs"])
    if state.get("mode") == "m3_osc_action":
        out["m3_osc_nudges"] = state.get("m3_osc_nudges", 0)
        out["m3_rep_confirms"] = state.get("m3_rep_confirms", 0)
    if "m5" in ACTIVE_DETECTORS.get(state.get("mode"), set()):
        out["tecd_T_k"] = state["tecd_T_k"]
        out["tecd_V_k"] = state["tecd_V_k"]
        out["tecd_c_k"] = state["tecd_c_k"]
        out["tecd_sigma_trial"] = state["tecd_sigma_trial"]
        out["tecd_sigma_think"] = state["tecd_sigma_think"]
        out["tecd_m_stag"] = state["tecd_m_stag"]
    if ACTIVE_DETECTORS.get(state.get("mode"), set()) & {"pace", "pace_opt"}:
        out["pace_c_k"] = state.get("pace_c_k", 0.0)
        out["pace_kind"] = state.get("pace_kind", "none")
        out["pace_progressed"] = int(bool(state.get("pace_progressed")))
    if "pace_opt" in ACTIVE_DETECTORS.get(state.get("mode"), set()):
        out["pace_c_peak"] = state.get("pace_c_peak")
        out["pace_c_first"] = state.get("pace_c_first")
        out["pace_opt_confirmed"] = int(bool(state.get("pace_opt_confirmed")))
    if record_traces:
        out["step_trace"] = list(state["step_trace"])
    return out


def maybe_stop_after_chunk(args, state, active, w_chunk):
    if "m1" in active and state["consecutive_loop_cycles"] >= args.loop_cycles_stop:
        return "verbatim_loop_exit"
    if uses_crc(args.mode) or "m3" in active or "m5" in active or "pace" in active or "pace_opt" in active:
        return None
    if state["W_k"] < args.w_ref:
        return None
    if w_chunk.get("m1", 0) >= 1.0:
        return "verbatim_loop_exit"
    if w_chunk.get("m2", 0) >= 1.0:
        return "novelty_exit"
    return "stagnation_fold"


def maybe_stop_after_probe(args, state, active, w_chunk):
    if "pace_opt" in active:
        return decide_pace_opt_exit(
            progressed=bool(state.get("pace_progressed")),
            kind=state.get("pace_kind") or "none",
            confirmed=bool(state.get("pace_opt_confirmed")),
            c_k=state.get("pace_c_k") or 0.0,
            c_peak=state.get("pace_c_peak"),
            c_first=state.get("pace_c_first"),
            w_k=state["W_k"],
            w_max=args.pace_w_max,
        )
    if "pace" in active:
        return decide_pace_exit(
            thinking_tokens=state["thinking_tokens"],
            t_min=args.pace_t_min,
            w_k=state["W_k"],
            w_max=args.pace_w_max,
            kind=state.get("pace_kind") or "none",
            c_k=state.get("pace_c_k") or 0.0,
            c_prev=state.get("pace_c_prev"),
            conf_low=args.pace_conf_low,
            conf_high=args.pace_conf_high,
            delta_c=args.pace_delta_c,
        )
    if "m5" in active:
        return decide_tecd_exit(
            t_k=state["tecd_T_k"],
            w_k=state["W_k"],
            m_stag=state["tecd_m_stag"],
            sigma_think_k=state["tecd_sigma_think"],
            sigma_think_prev=state["tecd_sigma_think_prev"],
            t_min=args.tecd_t_min,
            w_max=args.tecd_w_max,
            m_stag_stop=args.tecd_m_stag,
            tau_vol=args.tecd_tau_vol,
            b_max=args.tecd_b_max,
        )
    if "m1" in active and state["consecutive_loop_cycles"] >= args.loop_cycles_stop:
        return "verbatim_loop_exit"
    # m3_osc_action: independent actions; never fall through to W_k stagnation_fold.
    if args.mode == "m3_osc_action":
        locked = ""
        if state.get("trial_answers"):
            locked = state["trial_answers"][-1]
        last_prob = None
        probs = state.get("trial_answer_probs")
        if probs:
            last_prob = (probs[-1] or {}).get("prob")
        suspicious = repetition_lock_followed_switch(
            state.get("trial_answers") or [], locked
        ) or probe_confidence_is_weak(last_prob, args.m3_rep_conf_min)
        return decide_m3_osc_action(
            thinking_tokens=state["thinking_tokens"],
            min_think_tokens=args.m3_min_think_tokens,
            oscillation_hits=state["oscillation_hits"],
            repetition_hits=state["repetition_hits"],
            oscillation_hits_stop=args.oscillation_hits_stop,
            repetition_hits_stop=args.repetition_hits_stop,
            last_kind=state.get("last_m3_kind") or "none",
            nudges=state.get("m3_osc_nudges", 0),
            rep_confirms=state.get("m3_rep_confirms", 0),
            suspicious_lock=suspicious,
            rep_extend=args.m3_rep_extend,
            osc_hard_stop=args.m3_osc_hard_stop,
        )
    if "m3" in active and state["thinking_tokens"] >= args.m3_min_think_tokens:
        if state["oscillation_hits"] >= args.oscillation_hits_stop:
            return "oscillation_exit"
        if state["repetition_hits"] >= args.repetition_hits_stop:
            return "oscillation_exit"
    if uses_crc(args.mode):
        step_k = state["thinking_steps"] if state["thinking_steps"] > 0 else 1
        decision = decide_corridor_exit(
            step_k,
            state["W_k"],
            state["pred_prob"],
            state["prev_prob"],
            args.lambda_plus,
            args.lambda_low,
            args.w_ref,
            args.beta,
        )
        if decision != "continue":
            return decision
    elif state["W_k"] >= args.w_ref and state["thinking_steps"] >= 1:
        if w_chunk.get("m2", 0) >= 1.0:
            return "novelty_exit"
        if w_chunk.get("m3", 0) > 0:
            if active == {"m3"}:
                return None
            return "oscillation_exit"
        return "stagnation_fold"
    return None


def main():
    args = parse_args()
    if args.mode == "m2_leaky_accum" and not 0.0 <= args.leaky_lambda < 1.0:
        raise SystemExit("--leaky_lambda must be in [0, 1)")
    if args.model_context_len is None:
        args.model_context_len = args.max_len + 8000
    apply_conformal_file(args)
    think_limit_tokens = int(args.max_len * args.think_ratio)
    active = ACTIVE_DETECTORS[args.mode]
    if args.dump_token_probs is None:
        args.dump_token_probs = 1 if args.mode in TOKEN_PROBS_MODES else 0
    dump_tp = dumps_token_probs(args.mode, args.dump_token_probs)
    args.dump_token_probs = 1 if dump_tp else 0
    if "m5" in active and args.tecd_b_max is None:
        args.tecd_b_max = think_limit_tokens
    if args.record_traces == 1 and str(args.split).lower() == "test":
        print("Warning: recording traces on test is allowed for debugging but must not be used for calibration.")

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    questions, dataset_path = load_questions(args.dataset_dir, args.dataset, args.split)
    if not questions:
        raise SystemExit(f"No questions in {dataset_path}")
    args.dataset_path = dataset_path
    if args.num_samples > 0 and args.num_samples < len(questions):
        questions = random.Random(args.seed).sample(questions, args.num_samples)

    meta = build_metadata(args, "run_method.py")
    run_dir, output_file, done = open_run(args.output_path, meta)
    checkpoint = Checkpoint(output_file, args.batch_size, done)
    token_probs_path = os.path.join(run_dir, "token_probs.jsonl")
    token_probs_ckpt = Checkpoint(token_probs_path, args.batch_size, done) if dump_tp else None
    if dump_tp:
        print(f"Token probs dump enabled -> {token_probs_path}")

    llm = LLM(
        model=args.model_name_or_path,
        dtype=args.dtype,
        max_model_len=args.model_context_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        enable_prefix_caching=bool(args.enable_prefix_caching),
        enforce_eager=bool(args.enforce_eager),
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if "m5" in active:
        raw_cues = [c.strip() for c in (args.tecd_atp_cues or "").split(",") if c.strip()]
        if not raw_cues:
            raw_cues = [args.continue_str]
        expanded = []
        for cue in raw_cues:
            expanded.extend([cue, cue.lower(), cue.capitalize()])
        continue_strs = list(dict.fromkeys(expanded))
    else:
        continue_str = args.continue_str
        continue_strs = list(
            dict.fromkeys([continue_str, continue_str.lower(), continue_str.capitalize()])
        )
    last_token_strs = ["</think>"]
    answer_prompt_str = "\n**Final Answer**\n\\boxed"
    af_suffix = "\n\n**Final Answer:**\n\\boxed{"
    if "gpqa" in args.dataset:
        answer_prompt_str = "\n**Final Answer**\nI believe the final answer, rather than the option, is \\boxed"
        af_suffix = "\n\n**Final Answer:**\nI believe the final answer, rather than the option, is \\boxed{"
    af_suffix_tokens = ntok(tokenizer, af_suffix)
    effective_af_reserve = args.af_reserve_tokens if args.af == 1 else 0

    last_token_ids = set()
    for s in last_token_strs:
        ids = tokenizer.encode(s, add_special_tokens=False)
        last_token_ids.update(ids)

    generation_stop_wait = continue_strs + last_token_strs + [tokenizer.eos_token]
    generation_stop_block = last_token_strs + [tokenizer.eos_token]
    pred_prob_stop_tokens = [" }", "}\n", "}\n\n", "}.", "}.\n", "}\\", "}}", ")}", ")}.", ")}\n"]
    answer_stop_tokens = [tokenizer.eos_token]
    af_stop_tokens = ["\n", tokenizer.eos_token]

    questions_state = {}
    for i, question_data in enumerate(questions):
        if i in checkpoint.done:
            continue
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question_data["problem"]},
        ]
        formatted_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        state = {
            "question_data": question_data,
            "state": "needs_thought_chunk",
            "formatted_prompt": formatted_prompt,
            "current_full_sequence": formatted_prompt,
            "generated_thinking_history": "",
            "generated_answer_history": "",
            "think_closed": False,
            "pred_prob": 0.0,
            "prev_prob": None,
            "thinking_steps": 0,
            "probe_tokens": 0,
            "thinking_tokens": 0,
            "answer_tokens": 0,
            "W_k": 0.0,
            "W_k_components": (
                {"m1": 0.0, "m2": 0.0, "m3": 0.0, "m4": 0.0, "m5": 0.0}
                if "m5" in active
                else (
                    {"pace": 0.0}
                    if "pace" in active
                    else (
                        {"pace_opt": 0.0}
                        if "pace_opt" in active
                        else {"m1": 0.0, "m2": 0.0, "m3": 0.0, "m4": 0.0}
                    )
                )
            ),
            "seen_entities": set(),
            "seen_trigrams": set(),
            "trial_answers": [],
            "trial_answer_probs": [] if dump_tp else None,
            "consecutive_loop_cycles": 0,
            "m1_nudges": 0,
            "oscillation_hits": 0,
            "repetition_hits": 0,
            "last_m3_kind": "none",
            "m3_osc_nudges": 0,
            "m3_osc_nudge_prev": "",
            "m3_rep_confirms": 0,
            "tecd_T_k": 0,
            "tecd_V_k": 0.0,
            "tecd_V_prev": None,
            "tecd_c_k": 0.0,
            "tecd_sigma_trial": 0.0,
            "tecd_sigma_think": None,
            "tecd_sigma_think_prev": None,
            "tecd_m_stag": 0,
            "tecd_delta_v": None,
            "tecd_eta_k": None,
            "pace_c_k": 0.0,
            "pace_c_prev": None,
            "pace_c_peak": None,
            "pace_c_first": None,
            "pace_kind": "none",
            "pace_progressed": False,
            "pace_opt_confirm": None,
            "pace_opt_confirmed": False,
            "pace_opt_seen": set(),
            "last_chunk_text": "",
            "last_chunk_tokens": 0,
            "last_weights": {"m1": 0.0, "m2": 0.0, "m3": 0.0, "m4": 0.0},
            "step_trace": [],
            "token_prob_steps": [] if dump_tp else None,
            "error_message": None,
            "question_index": i,
            "split": args.split,
            "mode": args.mode,
            "output_dict": {},
        }
        state.update(empty_flags())
        questions_state[i] = state

    active_indices = list(questions_state.keys())
    already_done = sum(i in checkpoint.done for i in range(len(questions)))
    pbar = tqdm(total=len(questions), initial=already_done, desc=f"mode={args.mode}")
    start = time.time()

    def record_token_probs(state, step_type, token_ids, logprobs_list):
        if not dump_tp or state.get("token_prob_steps") is None:
            return
        state["token_prob_steps"].append(
            {
                "type": step_type,
                "thinking_steps": state.get("thinking_steps", 0),
                "tokens": extract_token_prob_entries(
                    token_ids,
                    logprobs_list=logprobs_list,
                    tokenizer=tokenizer,
                ),
            }
        )

    def annotate_trial_answer_probs(state, trial_text, trial_norm):
        """Attach trial text/norm and aggregate logprob/prob to the latest probe step."""
        if not dump_tp:
            return
        summary = {
            "n_tokens": 0,
            "n_with_logprob": 0,
            "logprob": None,
            "logprob_mean": None,
            "prob": None,
            "prob_mean": None,
        }
        if state.get("token_prob_steps"):
            for step in reversed(state["token_prob_steps"]):
                if step.get("type") != "prob_check_gen":
                    continue
                tokens = step.get("tokens") or []
                summary = summarize_token_prob_entries(tokens)
                step["trial_text"] = trial_text
                step["trial_norm"] = trial_norm
                step["trial_logprob"] = summary["logprob"]
                step["trial_logprob_mean"] = summary["logprob_mean"]
                step["trial_prob"] = summary["prob"]
                step["trial_prob_mean"] = summary["prob_mean"]
                break
        if state.get("trial_answer_probs") is not None:
            state["trial_answer_probs"].append(
                {
                    "trial_text": trial_text,
                    "trial_norm": trial_norm,
                    "logprob": summary["logprob"],
                    "logprob_mean": summary["logprob_mean"],
                    "prob": summary["prob"],
                    "prob_mean": summary["prob_mean"],
                    "n_tokens": summary["n_tokens"],
                    "n_with_logprob": summary["n_with_logprob"],
                }
            )

    def mark_done(q_idx):
        state = questions_state[q_idx]
        record = state.get("output_dict")
        if record:
            checkpoint.add(record)
        if token_probs_ckpt is not None and state.get("token_prob_steps") is not None:
            token_probs_ckpt.add(
                {
                    "index": state["question_index"],
                    "mode": args.mode,
                    "steps": list(state["token_prob_steps"]),
                }
            )
        if q_idx in active_indices:
            active_indices.remove(q_idx)
            pbar.update(1)

    def close_think(state):
        if not state["think_closed"]:
            if state["generated_thinking_history"].rstrip().endswith("</think>"):
                state["generated_thinking_history"] += "\n\n"
            else:
                state["generated_thinking_history"] += "\n</think>\n\n"
            state["think_closed"] = True

    def go_answer(state, reason=None):
        if reason:
            apply_exit_flag(state, reason)
        state["state"] = "needs_answer"

    def go_answer_forcing(state, reason=None):
        if reason:
            apply_exit_flag(state, reason)
        close_think(state)
        state["state"] = "answer_forcing"

    def handle_m1_trigger(state):
        if args.m1_action == "nudge_then_af" and state["m1_nudges"] == 0:
            state["m1_nudges"] += 1
            state["consecutive_loop_cycles"] = 0
            state["W_k"] = 0.0
            state["generated_thinking_history"] += args.m1_nudge_str
            state["current_full_sequence"] = (
                state["formatted_prompt"] + state["generated_thinking_history"]
            )
            state["thinking_tokens"] = ntok(tokenizer, state["generated_thinking_history"])
            state["state"] = "needs_thought_chunk"
            return
        go_answer_forcing(state, "verbatim_loop_exit")

    def handle_m3_osc_nudge(state, current_ans: str, previous_ans: str):
        """One-shot oscillation nudge: keep counters/W_k, continue thinking."""
        state["m3_osc_nudges"] = int(state.get("m3_osc_nudges") or 0) + 1
        nudge = format_m3_osc_nudge(current_ans, previous_ans, args.m3_osc_nudge_str)
        state["generated_thinking_history"] += nudge
        state["current_full_sequence"] = (
            state["formatted_prompt"] + state["generated_thinking_history"]
        )
        state["thinking_tokens"] = ntok(tokenizer, state["generated_thinking_history"])
        state["state"] = "needs_thought_chunk"

    def handle_m3_rep_confirm(state, answer: str):
        """One confirmation before a repetition commit. Does not reset the streak."""
        state["m3_rep_confirms"] = int(state.get("m3_rep_confirms") or 0) + 1
        nudge = format_m3_rep_confirm(answer, args.m3_rep_confirm_str)
        state["generated_thinking_history"] += nudge
        state["current_full_sequence"] = (
            state["formatted_prompt"] + state["generated_thinking_history"]
        )
        state["thinking_tokens"] = ntok(tokenizer, state["generated_thinking_history"])
        state["state"] = "needs_thought_chunk"

    while active_indices:
        batch_prompts = []
        batch_params = []
        batch_info = []
        count = 0
        snapshot = active_indices[:]
        for q_idx in snapshot:
            if count >= args.batch_size:
                break
            state = questions_state[q_idx]
            if state["state"] in ("finished", "error"):
                continue
            try:
                seq_len = ntok(tokenizer, state["current_full_sequence"])
                think_len = ntok(tokenizer, state["generated_thinking_history"])
                initial_prompt_len = ntok(tokenizer, state["formatted_prompt"])
                remaining_ctx = args.model_context_len - seq_len
                prompt_for_batch = None
                sampling = None
                step_type = None

                if state["state"] in ("needs_thought_chunk", "needs_prob_check") and remaining_ctx <= 0:
                    state["state"] = "error"
                    state["error_message"] = "Exceeded model context window"
                    state["output_dict"] = build_output_dict(
                        state,
                        state["generated_thinking_history"] + "\n" + state["error_message"],
                        args.record_traces,
                    )
                    mark_done(q_idx)
                    continue

                if state["state"] == "needs_thought_chunk":
                    if "m5" in active:
                        b_cap = args.tecd_b_max if args.tecd_b_max is not None else think_limit_tokens
                        max_new = min(
                            think_limit_tokens - think_len,
                            b_cap - state["tecd_T_k"],
                            remaining_ctx,
                        )
                        if max_new <= 0:
                            if state["tecd_T_k"] >= b_cap:
                                go_answer(state, "tecd_budget_cap")
                            else:
                                state["too_long"] = 1
                                go_answer(state, "too_long")
                        else:
                            prompt_for_batch = state["current_full_sequence"]
                            think_kwargs = dict(
                                max_tokens=min(args.block_tokens, max_new),
                                temperature=args.temperature,
                                top_p=args.top_p,
                                stop=(
                                    generation_stop_wait
                                    if state["thinking_steps"] < args.max_judge_steps
                                    else generation_stop_block
                                ),
                            )
                            if needs_think_logprobs(args.mode) or dump_tp:
                                think_kwargs["logprobs"] = 1
                            sampling = SamplingParams(**think_kwargs)
                            step_type = "think"
                    else:
                        max_new = min(think_limit_tokens - think_len, remaining_ctx)
                        if max_new <= 0:
                            state["too_long"] = 1
                            go_answer(state, "too_long")
                        else:
                            prompt_for_batch = state["current_full_sequence"]
                            think_kwargs = dict(
                                max_tokens=min(args.block_tokens, max_new),
                                temperature=args.temperature,
                                top_p=args.top_p,
                                stop=(
                                    generation_stop_wait
                                    if state["thinking_steps"] < args.max_judge_steps
                                    else generation_stop_block
                                ),
                            )
                            if dump_tp:
                                think_kwargs["logprobs"] = 1
                            sampling = SamplingParams(**think_kwargs)
                            step_type = "think"

                elif state["state"] == "needs_prob_check":
                    prompt_for_prob = state["current_full_sequence"] + answer_prompt_str
                    probe_kwargs = dict(
                        max_tokens=args.prob_check_max_tokens,
                        temperature=0.0,
                        stop=pred_prob_stop_tokens,
                    )
                    if needs_logprobs(args.mode) or dump_tp:
                        probe_kwargs["logprobs"] = 1
                    sampling = SamplingParams(**probe_kwargs)
                    prompt_for_batch = prompt_for_prob
                    step_type = "prob_check_gen"

                if state["state"] == "needs_answer":
                    close_think(state)
                    final_prompt = state["formatted_prompt"] + state["generated_thinking_history"]
                    mode, max_new_ans = compute_answer_budget(
                        total_max_len=args.max_len,
                        model_context_len=args.model_context_len,
                        initial_prompt_len=initial_prompt_len,
                        answer_prompt_len=ntok(tokenizer, final_prompt),
                        af_enabled=(args.af == 1),
                        af_reserve_tokens=effective_af_reserve,
                        af_suffix_tokens=af_suffix_tokens,
                    )
                    if mode == "skip":
                        state["state"] = "finished"
                        state["output_dict"] = build_output_dict(
                            state,
                            state["generated_thinking_history"] + "\nSkipped answer (length).",
                            args.record_traces,
                        )
                        mark_done(q_idx)
                        continue
                    if mode == "answer_forcing":
                        state["state"] = "answer_forcing"
                    else:
                        prompt_for_batch = final_prompt
                        ans_kwargs = dict(
                            max_tokens=max_new_ans,
                            temperature=args.temperature,
                            stop=answer_stop_tokens,
                            top_p=args.top_p,
                        )
                        if dump_tp:
                            ans_kwargs["logprobs"] = 1
                        sampling = SamplingParams(**ans_kwargs)
                        step_type = "answer"

                if state["state"] == "answer_forcing":
                    af_prompt = (
                        state["formatted_prompt"]
                        + state["generated_thinking_history"]
                        + state["generated_answer_history"]
                        + af_suffix
                    )
                    af_budget = compute_af_budget(
                        total_max_len=args.max_len,
                        model_context_len=args.model_context_len,
                        initial_prompt_len=initial_prompt_len,
                        af_prompt_len=ntok(tokenizer, af_prompt),
                        af_max_tokens=args.af_max_tokens,
                    )
                    if af_budget <= 0:
                        state["state"] = "finished"
                        state["output_dict"] = build_output_dict(
                            state,
                            state["generated_thinking_history"] + state["generated_answer_history"],
                            args.record_traces,
                        )
                        mark_done(q_idx)
                        continue
                    state["af_triggered"] = 1
                    prompt_for_batch = af_prompt
                    af_kwargs = dict(
                        max_tokens=af_budget,
                        temperature=0.0,
                        stop=af_stop_tokens,
                    )
                    if dump_tp:
                        af_kwargs["logprobs"] = 1
                    sampling = SamplingParams(**af_kwargs)
                    step_type = "answer_exit"

                if prompt_for_batch is None:
                    state["state"] = "error"
                    state["error_message"] = f"No prompt for state {state['state']}"
                    state["output_dict"] = build_output_dict(
                        state, state["error_message"], args.record_traces
                    )
                    mark_done(q_idx)
                    continue

                batch_prompts.append(prompt_for_batch)
                batch_params.append(sampling)
                batch_info.append((q_idx, step_type))
                count += 1
            except Exception as e:
                state["state"] = "error"
                state["error_message"] = str(e)
                state["output_dict"] = build_output_dict(state, str(e), args.record_traces)
                mark_done(q_idx)

        if not batch_prompts:
            stuck = [i for i in active_indices if questions_state[i]["state"] not in ("finished", "error")]
            if not stuck:
                break
            for q_idx in list(stuck):
                questions_state[q_idx]["state"] = "error"
                questions_state[q_idx]["error_message"] = "Unable to generate batch request"
                questions_state[q_idx]["output_dict"] = build_output_dict(
                    questions_state[q_idx], "batch abort", args.record_traces
                )
                mark_done(q_idx)
            break

        batch_outputs = llm.generate(batch_prompts, batch_params, use_tqdm=False)
        for i, output in enumerate(batch_outputs):
            q_idx, step_type = batch_info[i]
            state = questions_state[q_idx]
            if state["state"] in ("finished", "error"):
                continue
            try:
                if not output.outputs:
                    raise ValueError("empty vLLM output")
                completion = output.outputs[0]
                generated_text = completion.text
                generated_ids = completion.token_ids or []
                last_token_id = generated_ids[-1] if generated_ids else None
                record_token_probs(state, step_type, generated_ids, completion.logprobs)

                if step_type == "think":
                    history_before = state["generated_thinking_history"]
                    state["generated_thinking_history"] += generated_text
                    state["current_full_sequence"] = (
                        state["formatted_prompt"] + state["generated_thinking_history"]
                    )
                    delta_t = len(generated_ids)
                    stop_reason = getattr(completion, "stop_reason", None)
                    state["last_stop_cue"] = (
                        stop_reason if stop_reason in continue_strs else None
                    )
                    state["last_chunk_text"] = generated_text
                    state["last_chunk_tokens"] = delta_t
                    state["thinking_tokens"] = ntok(tokenizer, state["generated_thinking_history"])
                    state["thinking_steps"] += 1
                    if "m5" in active:
                        state["tecd_T_k"] += delta_t
                        state["tecd_sigma_think"] = compute_think_volatility(
                            logprobs_list=completion.logprobs,
                            token_ids=generated_ids,
                        )

                    w1, overlap = compute_verbatim_loop_weight(
                        generated_text,
                        history_before,
                        n=args.ngram_n,
                        threshold=args.ngram_overlap_thr,
                    )
                    if "m1" in active:
                        if w1 >= 1.0:
                            state["consecutive_loop_cycles"] += 1
                        else:
                            state["consecutive_loop_cycles"] = 0
                    w2, nu, seen_e, seen_t = compute_novelty_weight(
                        generated_text, state["seen_entities"], state["seen_trigrams"]
                    )
                    state["seen_entities"] = seen_e
                    state["seen_trigrams"] = seen_t
                    weights = {"m1": w1 if "m1" in active else 0.0, "m2": w2 if "m2" in active else 0.0, "m3": 0.0, "m4": 0.0}
                    state["last_weights"] = weights
                    state["last_nu"] = nu
                    state["last_overlap"] = overlap

                    if last_token_id in last_token_ids or "</think>" in generated_text:
                        go_answer(state, "regular_end")
                        continue

                    if "m1" in active and state["consecutive_loop_cycles"] >= args.loop_cycles_stop:
                        w = combine_weights(weights, active)
                        state["W_k"] += w * delta_t
                        for key in ("m1", "m2"):
                            if key in active:
                                state["W_k_components"][key] += weights[key] * delta_t
                        handle_m1_trigger(state)
                        continue

                    skip_m3_only_probe = (
                        "m3" in active
                        and not (active & {"m4", "m5"})
                        and state["thinking_tokens"] < args.m3_min_think_tokens
                    )
                    if not needs_probe(args.mode) or skip_m3_only_probe:
                        w = combine_weights(weights, active)
                        if args.mode == "m2_leaky_accum":
                            state["W_k"] = leaky_accum(state["W_k"], w, delta_t, args.leaky_lambda)
                            state["W_k_components"]["m2"] = leaky_accum(
                                state["W_k_components"]["m2"], weights["m2"], delta_t, args.leaky_lambda
                            )
                        else:
                            state["W_k"] += w * delta_t
                            for key in ("m1", "m2"):
                                if key in active:
                                    state["W_k_components"][key] += weights[key] * delta_t
                        if args.record_traces:
                            state["step_trace"].append(
                                {
                                    "step": state["thinking_steps"],
                                    "thinking_tokens": state["thinking_tokens"],
                                    "delta_t": delta_t,
                                    "W_k": state["W_k"],
                                    "weights": dict(weights),
                                    "overlap": overlap,
                                    "nu": nu,
                                }
                            )
                        reason = maybe_stop_after_chunk(args, state, active, weights)
                        if reason == "verbatim_loop_exit":
                            handle_m1_trigger(state)
                        elif reason:
                            go_answer(state, reason)
                        else:
                            cue = state.get("last_stop_cue")
                            if (
                                cue
                                and state["thinking_steps"] < args.max_judge_steps
                                and not any(
                                    state["current_full_sequence"].strip().endswith(s)
                                    for s in continue_strs
                                )
                            ):
                                state["current_full_sequence"] += cue
                                state["generated_thinking_history"] += cue
                            state["state"] = "needs_thought_chunk"
                    else:
                        state["state"] = "needs_prob_check"

                elif step_type == "prob_check_gen":
                    state["probe_tokens"] += len(generated_ids)
                    trial = generated_text
                    norm = normalize_trial_answer(trial, args.dataset)
                    annotate_trial_answer_probs(state, trial_text=trial, trial_norm=norm)
                    delta_t = state["last_chunk_tokens"]
                    if "m5" in active:
                        if norm:
                            state["trial_answers"].append(norm)
                        v_k, c_k, sigma_trial = compute_tecd_information_value(
                            logprobs_list=completion.logprobs,
                            token_ids=generated_ids,
                            alpha=args.tecd_alpha,
                            gamma=args.tecd_gamma,
                            skip_first=True,
                        )
                        new_w_k, new_m_stag, delta_v, eta_k, w5 = update_tecd_divergence(
                            v_k=v_k,
                            v_prev=state["tecd_V_prev"],
                            delta_t=delta_t,
                            w_prev=state["W_k"],
                            m_stag_prev=state["tecd_m_stag"],
                            delta_min=args.tecd_delta_min,
                        )
                        state["tecd_c_k"] = c_k
                        state["tecd_sigma_trial"] = sigma_trial
                        state["tecd_V_k"] = v_k
                        state["tecd_delta_v"] = delta_v
                        state["tecd_eta_k"] = eta_k
                        state["tecd_m_stag"] = new_m_stag
                        state["pred_prob"] = c_k
                        state["W_k"] = new_w_k
                        state["W_k_components"]["m5"] += w5 * delta_t
                        weights = dict(state["last_weights"])
                        weights["m5"] = w5
                        state["last_weights"] = weights

                        if args.record_traces:
                            state["step_trace"].append(
                                {
                                    "step": state["thinking_steps"],
                                    "thinking_tokens": state["thinking_tokens"],
                                    "delta_t": delta_t,
                                    "T_k": state["tecd_T_k"],
                                    "W_k": state["W_k"],
                                    "m_stag": state["tecd_m_stag"],
                                    "V_k": v_k,
                                    "delta_V": delta_v,
                                    "eta_k": eta_k,
                                    "c_k": c_k,
                                    "pred_prob": c_k,
                                    "sigma_trial": sigma_trial,
                                    "sigma_think": state["tecd_sigma_think"],
                                    "weights": dict(weights),
                                    "trial_text": trial,
                                    "trial_norm": norm,
                                }
                            )

                        think_len = ntok(tokenizer, state["generated_thinking_history"])
                        reason = maybe_stop_after_probe(args, state, active, weights)
                        if reason:
                            go_answer(state, reason)
                        elif think_len >= think_limit_tokens - 50:
                            state["too_long"] = 1
                            go_answer(state, "too_long")
                        else:
                            cue = state.get("last_stop_cue")
                            if (
                                cue
                                and state["thinking_steps"] < args.max_judge_steps
                                and not any(
                                    state["current_full_sequence"].strip().endswith(s)
                                    for s in continue_strs
                                )
                            ):
                                state["current_full_sequence"] += cue
                                state["generated_thinking_history"] += cue
                            state["state"] = "needs_thought_chunk"
                        state["tecd_V_prev"] = state["tecd_V_k"]
                        state["tecd_sigma_think_prev"] = state["tecd_sigma_think"]
                    elif "pace_opt" in active:
                        prev_trial = state["trial_answers"][-1] if state["trial_answers"] else ""
                        kind = "none"
                        if norm and prev_trial:
                            _w3, kind = compute_trial_stagnation(norm, state["trial_answers"])
                        c_k = compute_probe_geomean(
                            logprobs_list=completion.logprobs,
                            token_ids=generated_ids,
                            skip_first=True,
                        )
                        first_probe = state.get("pace_c_first") is None
                        peak_before = state.get("pace_c_peak")
                        seen = state.setdefault("pace_opt_seen", set())
                        new_answer = bool(norm) and norm not in seen
                        conf_new_peak = (
                            (not first_probe)
                            and peak_before is not None
                            and float(c_k) > float(peak_before)
                        )
                        progressed = pace_opt_progressed(
                            first_probe=first_probe,
                            new_answer=new_answer,
                            conf_new_peak=conf_new_peak,
                        )
                        confirmed, next_confirm = pace_opt_confirmed(
                            kind=kind,
                            answer=norm,
                            confirm_answer=state.get("pace_opt_confirm"),
                        )
                        w_prev = state["W_k"]
                        state["W_k"] = update_pace_budget(w_prev, delta_t, progressed)
                        state["W_k_components"]["pace_opt"] = state["W_k"]
                        if first_probe:
                            state["pace_c_first"] = c_k
                            state["pace_c_peak"] = c_k
                        else:
                            state["pace_c_peak"] = max(float(peak_before), float(c_k))
                        if norm:
                            seen.add(norm)
                        state["pace_c_k"] = c_k
                        state["pace_kind"] = kind
                        state["pace_progressed"] = progressed
                        state["pace_opt_confirm"] = next_confirm
                        state["pace_opt_confirmed"] = confirmed
                        state["pred_prob"] = c_k
                        if kind == "oscillation":
                            state["oscillation_hits"] += 1
                        elif kind == "repetition":
                            state["repetition_hits"] += 1
                        if norm:
                            state["trial_answers"].append(norm)
                        if args.record_traces:
                            state["step_trace"].append(
                                {
                                    "step": state["thinking_steps"],
                                    "thinking_tokens": state["thinking_tokens"],
                                    "delta_t": delta_t,
                                    "W_k": state["W_k"],
                                    "c_k": c_k,
                                    "c_peak": state.get("pace_c_peak"),
                                    "c_first": state.get("pace_c_first"),
                                    "pace_kind": kind,
                                    "progressed": progressed,
                                    "confirmed": confirmed,
                                    "trial_text": trial,
                                    "trial_norm": norm,
                                }
                            )
                        think_len = ntok(tokenizer, state["generated_thinking_history"])
                        reason = maybe_stop_after_probe(args, state, active, state["last_weights"])
                        if reason:
                            go_answer(state, reason)
                        elif think_len >= think_limit_tokens - 50:
                            state["too_long"] = 1
                            go_answer(state, "too_long")
                        else:
                            cue = state.get("last_stop_cue")
                            if (
                                cue
                                and state["thinking_steps"] < args.max_judge_steps
                                and not any(
                                    state["current_full_sequence"].strip().endswith(s)
                                    for s in continue_strs
                                )
                            ):
                                state["current_full_sequence"] += cue
                                state["generated_thinking_history"] += cue
                            state["state"] = "needs_thought_chunk"
                    elif "pace" in active:
                        prev_trial = state["trial_answers"][-1] if state["trial_answers"] else ""
                        kind = "none"
                        if norm and prev_trial:
                            _w3, kind = compute_trial_stagnation(norm, state["trial_answers"])
                        c_k = compute_probe_geomean(
                            logprobs_list=completion.logprobs,
                            token_ids=generated_ids,
                            skip_first=True,
                        )
                        c_prev = state.get("pace_c_prev")
                        answer_changed = bool(norm) and (not prev_trial or norm != prev_trial)
                        conf_increased = c_prev is not None and (c_k - float(c_prev)) > args.pace_delta_c
                        new_content = float(state.get("last_nu") or 0.0) > 0.0
                        progressed = pace_progressed(
                            answer_changed=answer_changed,
                            conf_increased=conf_increased,
                            new_content=new_content,
                        )
                        # First probe has no history: treat as progress so W starts at 0.
                        if c_prev is None and not prev_trial:
                            progressed = True
                        w_prev = state["W_k"]
                        state["W_k"] = update_pace_budget(w_prev, delta_t, progressed)
                        state["W_k_components"]["pace"] = state["W_k"]
                        state["pace_c_k"] = c_k
                        state["pace_kind"] = kind
                        state["pace_progressed"] = progressed
                        state["pred_prob"] = c_k
                        if kind == "oscillation":
                            state["oscillation_hits"] += 1
                        elif kind == "repetition":
                            state["repetition_hits"] += 1
                        if norm:
                            state["trial_answers"].append(norm)
                        if args.record_traces:
                            state["step_trace"].append(
                                {
                                    "step": state["thinking_steps"],
                                    "thinking_tokens": state["thinking_tokens"],
                                    "delta_t": delta_t,
                                    "W_k": state["W_k"],
                                    "c_k": c_k,
                                    "pace_kind": kind,
                                    "progressed": progressed,
                                    "nu": state.get("last_nu"),
                                    "trial_text": trial,
                                    "trial_norm": norm,
                                }
                            )
                        think_len = ntok(tokenizer, state["generated_thinking_history"])
                        reason = maybe_stop_after_probe(args, state, active, state["last_weights"])
                        if reason:
                            go_answer(state, reason)
                        elif think_len >= think_limit_tokens - 50:
                            state["too_long"] = 1
                            go_answer(state, "too_long")
                        else:
                            cue = state.get("last_stop_cue")
                            if (
                                cue
                                and state["thinking_steps"] < args.max_judge_steps
                                and not any(
                                    state["current_full_sequence"].strip().endswith(s)
                                    for s in continue_strs
                                )
                            ):
                                state["current_full_sequence"] += cue
                                state["generated_thinking_history"] += cue
                            state["state"] = "needs_thought_chunk"
                        state["pace_c_prev"] = c_k
                    else:
                        w3, oscillating, repeating = 0.0, False, False
                        m3_kind = "none"
                        prev_trial = ""
                        if state["trial_answers"]:
                            prev_trial = state["trial_answers"][-1]
                        if "m3" in active and state["thinking_tokens"] >= args.m3_min_think_tokens:
                            if args.mode == "m3_osc_action":
                                w3, m3_kind = compute_trial_stagnation(
                                    norm,
                                    state["trial_answers"],
                                    oscillation_weight=args.oscillation_weight,
                                    repetition_weight=args.repetition_weight,
                                )
                            else:
                                w3, m3_kind = compute_trial_stagnation(norm, state["trial_answers"])
                            if m3_kind == "oscillation":
                                oscillating = True
                                state["oscillation_hits"] += 1
                                state["repetition_hits"] = 0
                            elif m3_kind == "repetition":
                                repeating = True
                                state["repetition_hits"] += 1
                            elif norm:
                                state["repetition_hits"] = 0
                            if args.mode == "m3_osc_action" and m3_kind != "repetition":
                                state["m3_rep_confirms"] = 0
                            state["last_m3_kind"] = m3_kind
                            if m3_kind == "oscillation":
                                state["m3_osc_nudge_prev"] = prev_trial
                        else:
                            state["last_m3_kind"] = "none"
                        if norm:
                            state["trial_answers"].append(norm)

                        c_k = 0.0
                        w4 = 0.0
                        if "m4" in active:
                            c_k = compute_bottom_penalized_confidence(logprobs_list=completion.logprobs)
                            w4, _delta = compute_drift_weight(c_k, state["prev_prob"])
                        state["pred_prob"] = c_k if "m4" in active else state["pred_prob"]

                        weights = dict(state["last_weights"])
                        weights["m3"] = w3 if "m3" in active else 0.0
                        weights["m4"] = w4 if "m4" in active else 0.0
                        w = combine_weights(weights, active)
                        state["W_k"] += w * delta_t
                        for key in ("m1", "m2", "m3", "m4"):
                            if key in active:
                                state["W_k_components"][key] += weights[key] * delta_t
                        state["last_weights"] = weights

                        if args.record_traces:
                            state["step_trace"].append(
                                {
                                    "step": state["thinking_steps"],
                                    "thinking_tokens": state["thinking_tokens"],
                                    "delta_t": delta_t,
                                    "W_k": state["W_k"],
                                    "weights": dict(weights),
                                    "overlap": state.get("last_overlap"),
                                    "nu": state.get("last_nu"),
                                    "trial_text": trial,
                                    "trial_norm": norm,
                                    "pred_prob": c_k,
                                    "c_k": c_k,
                                    "oscillating": oscillating,
                                    "repeating": repeating,
                                    "m3_kind": m3_kind,
                                }
                            )

                        think_len = ntok(tokenizer, state["generated_thinking_history"])
                        if think_len >= think_limit_tokens - 50:
                            state["too_long"] = 1
                            go_answer(state, "too_long")
                        else:
                            reason = maybe_stop_after_probe(args, state, active, weights)
                            if reason == "verbatim_loop_exit":
                                handle_m1_trigger(state)
                            elif reason == "oscillation_nudge":
                                handle_m3_osc_nudge(
                                    state,
                                    current_ans=norm,
                                    previous_ans=state.get("m3_osc_nudge_prev") or prev_trial,
                                )
                            elif reason == "repetition_confirm":
                                handle_m3_rep_confirm(state, answer=norm)
                            elif reason:
                                go_answer(state, reason)
                            else:
                                cue = state.get("last_stop_cue")
                                if (
                                    cue
                                    and state["thinking_steps"] < args.max_judge_steps
                                    and not any(
                                        state["current_full_sequence"].strip().endswith(s)
                                        for s in continue_strs
                                    )
                                ):
                                    state["current_full_sequence"] += cue
                                    state["generated_thinking_history"] += cue
                                state["state"] = "needs_thought_chunk"
                        state["prev_prob"] = state["pred_prob"] if "m4" in active else state["prev_prob"]

                elif step_type == "answer":
                    state["generated_answer_history"] += generated_text
                    state["answer_tokens"] = ntok(tokenizer, state["generated_answer_history"])
                    if args.af == 1 and not has_complete_boxed(state["generated_answer_history"]):
                        state["state"] = "answer_forcing"
                    else:
                        state["state"] = "finished"
                        final = state["generated_thinking_history"] + state["generated_answer_history"]
                        state["output_dict"] = build_output_dict(state, final, args.record_traces)
                        mark_done(q_idx)

                elif step_type == "answer_exit":
                    state["probe_tokens"] += len(generated_ids)
                    closed = close_unbalanced_boxed_tail(generated_text)
                    if closed:
                        state["generated_answer_history"] += af_suffix + closed
                    state["answer_tokens"] = ntok(tokenizer, state["generated_answer_history"])
                    state["state"] = "finished"
                    final = state["generated_thinking_history"] + state["generated_answer_history"]
                    state["output_dict"] = build_output_dict(state, final, args.record_traces)
                    mark_done(q_idx)
            except Exception as e:
                state["state"] = "error"
                state["error_message"] = str(e)
                state["output_dict"] = build_output_dict(state, f"Error: {e}", args.record_traces)
                mark_done(q_idx)

    pbar.close()
    checkpoint.flush()
    if token_probs_ckpt is not None:
        token_probs_ckpt.flush()
        print(f"Token probs written -> {token_probs_path}")
    elapsed = time.time() - start
    print(f"Finished mode={args.mode}: {len(checkpoint.done)} rows in {elapsed:.1f}s -> {output_file}")


if __name__ == "__main__":
    main()
