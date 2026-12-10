import warnings
warnings.filterwarnings("ignore")  # Ignore all warnings

import os
import json
import time
import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from vllm.outputs import CompletionOutput
from typing import Any, Dict, List
from nltk import ngrams
from collections import Counter

from transformers import AutoTokenizer
from tqdm import tqdm
from vllm import LLM, SamplingParams
from utils.run_store import Checkpoint, generation_metadata, open_run
from conformal_pacing import decide_corridor_exit
from utils.exit_guards import (
    close_unbalanced_boxed_tail,
    compute_af_budget,
    compute_answer_budget,
    has_complete_boxed,
)
import pdb

import math
import numpy as np
import random


def set_seeds(seed=42):
    # Set Python built-in random seed
    random.seed(seed)

    # Set NumPy random seed
    np.random.seed(seed)

    # Set PyTorch CPU random seed
    torch.manual_seed(seed)

    # If using GPU (especially CUDA)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)           # Set seed for current GPU
        torch.cuda.manual_seed_all(seed)       # Also effective for multi-GPU

        # For better reproducibility, enable cudnn determinism mode
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Optional: Set generator (for DataLoader with multi-threading)
    g = torch.Generator()
    g.manual_seed(seed)


def read_jsonl(file_path):
    """Read .jsonl file and return a list of dictionaries."""
    data = []
    if not os.path.exists(file_path):
        print(f"Warning: Dataset file not found at {file_path}")
        return data
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def seq_rep_n(last_thinking, cur_thinking, rep, n=1):
    pred = last_thinking
    target = cur_thinking

    pred_tokens = pred.split(' ')
    target_token = target.split(' ')

    ngs_pred = [ng for ng in ngrams(pred_tokens, n)]
    ngs_know = [ng for ng in ngrams(target_token, n)]
    intersection = list(set(ngs_pred) & set(ngs_know))
    overlap_num = len(intersection)

    if overlap_num == len(ngs_pred) and overlap_num == len(ngs_know):
        rep += 1

    return rep


# Function to calculate average max probability, mimicking Transformers version logic
def calculate_average_max_prob_from_logprobs(logprobs_list, policy='avg2') -> float:
    """
    Calculate average max token probability from logprobs list in vLLM CompletionOutput.
    Compute from the second generated token to the last token.
    policy: min, avg1: arithmetic mean, avg2: geometric mean
    """
    if not logprobs_list:
        print("Too few tokens to calculate valid average.")
        return 0.0

    num_tokens = len(logprobs_list)
    start_index = 1
    end_index = num_tokens

    if num_tokens <= start_index:
        print("Too few tokens to calculate valid average.")
        return 0.0

    total_prob_sum = 0.0
    log_prob_sum = 0.0  # For geometric mean
    count_for_average = 0
    min_prob = 1.0

    for i in range(start_index, end_index):
        # Ensure index is valid and corresponding logprobs entry is not empty
        if i < len(logprobs_list) and logprobs_list[i]:
            try:
                logprob_obj = list(logprobs_list[i].values())[0]
                # Ensure object has .logprob attribute
                if hasattr(logprob_obj, 'logprob'):
                    prob = torch.exp(torch.tensor(logprob_obj.logprob)).item()
                    if prob < min_prob:
                        min_prob = prob
                    total_prob_sum += prob
                    log_prob_sum += math.log(max(prob, 1e-10))
                    count_for_average += 1
                else:
                    print(f"Warning: Object at logprobs_list[{i}] doesn't have '.logprob' attribute.")
            except (IndexError, KeyError, AttributeError) as e:
                print(f"Warning: Unable to process logprobs at logprobs_list[{i}]: {e}")
        else:
            print(f"Warning: logprobs_list[{i}] is empty or invalid.")

    if count_for_average == 0:
        return 0.0

    # Calculate average
    if policy == 'min':
        result = min_prob
    elif policy == 'avg1':
        result = total_prob_sum / count_for_average
    elif policy == 'avg2':
        result = math.exp(log_prob_sum / count_for_average)
    else:
        raise ValueError(f"Unsupported policy: {policy}")

    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name_or_path', type=str, default="./DeepSeek-R1-Distill-Qwen-14B/")
    parser.add_argument('--dataset_dir', type=str, default="./data/")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--max-model-len", "--model-context-len", type=int, default=40000, dest="model_context_len")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--run_time", type=int, default=1)
    parser.add_argument("--no_thinking", type=int, default=0)
    parser.add_argument("--rep", type=int, default=0)
    parser.add_argument("--points", type=int, default=1)
    parser.add_argument("--af", type=int, default=1, help="2-stage answer forcing when \\boxed{...} is missing (1: on, 0: off)")
    parser.add_argument("--af_reserve_tokens", type=int, default=64, help="Token reserve buffer kept for stage-2 answer forcing")
    parser.add_argument("--af_max_tokens", type=int, default=32, help="Max tokens generated inside \\boxed{...} during answer forcing")
    parser.add_argument("--enable_prefix_caching", type=int, default=1, help="Enable vLLM automatic prefix caching (1: on, 0: off)")
    parser.add_argument("--max_judge_steps", type=int, default=10)
    parser.add_argument('--policy', type=str, default="avg1")

    parser.add_argument('--threshold', type=float, default=0.95)
    parser.add_argument('--max_generated_tokens', '--max-len', type=int, default=16384, dest="max_len")
    parser.add_argument('--dataset', type=str, default='math')
    parser.add_argument('--output_path', type=str, default='./outputs')
    parser.add_argument('--think_ratio', type=float, default=0.9, help="Ratio of thinking phase to max generated tokens")
    parser.add_argument('--batch_size', type=int, default=2000)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--top_p', type=float, default=1.0)

    parser.add_argument('--prob_check_max_tokens', type=int, default=20, help="Max tokens for probability check phase")
    parser.add_argument('--split', type=str, default='test', help="Dataset split jsonl name: test, train, or dev")
    parser.add_argument('--num_samples', type=int, default=0, help="If > 0, sample this many questions using --seed")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--record_traces', type=int, default=0, help="Save prob_trace (1/0). Pair with --split train|dev and --threshold 1 so checks are not censored")
    parser.add_argument('--use_conformal', type=int, default=0, help="Two-threshold conformal corridor (1/0)")
    parser.add_argument('--conformal_config', type=str, default='', help="JSON with lambda_plus, lambda_low, t_ref, beta")
    parser.add_argument('--lambda_plus', type=float, default=None, help="Upper threshold; default 0.95 or the config file")
    parser.add_argument('--lambda_low', type=float, default=None, help="Lower-threshold scale; default 0.0 or the config file")
    parser.add_argument('--t_ref', type=int, default=None, help="Reference thinking length; default 2000 or the config file")
    parser.add_argument('--beta', type=float, default=None, help="Fold acceleration; default 1.5 or the config file")

    args = parser.parse_args()
    return args


def apply_conformal_config(args):
    cfg = {}
    if args.conformal_config:
        with open(args.conformal_config, 'r', encoding='utf-8') as f:
            cfg = json.load(f)
    defaults = {'lambda_plus': 0.95, 'lambda_low': 0.0, 't_ref': 2000, 'beta': 1.5}
    for key, default in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, cfg.get(key, default))
    args.t_ref = int(args.t_ref)
    args.beta = float(args.beta)
    args.lambda_plus = float(args.lambda_plus)
    args.lambda_low = float(args.lambda_low)
    return args


def rq3_run_metadata(args):
    """Stage-1 metadata plus an RQ3 fingerprint.

    open_run only hashes MATCH_KEYS. RQ3 controls are not among them, so the
    fingerprint is appended to ``script`` (a match key) and the readable copy
    is stored under ``rq3``. Stage-1 runs keep script ``vllm-deer-stage1.py``.
    """
    meta = generation_metadata(args, "vllm_deer_rq3.py")
    rq3 = {
        "split": args.split,
        "num_samples": args.num_samples,
        "seed": args.seed,
        "record_traces": args.record_traces,
        "use_conformal": args.use_conformal,
        "lambda_plus": args.lambda_plus,
        "lambda_low": args.lambda_low,
        "t_ref": args.t_ref,
        "beta": args.beta,
    }
    meta["rq3"] = rq3
    meta["split"] = args.split
    # ponytail: run_store ignores unknown keys, so the RQ3 id rides in `script`.
    digest = hashlib.sha256(
        json.dumps(rq3, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:12]
    meta["script"] = f"vllm_deer_rq3.py#{digest}"
    return meta


def build_output_dict(state, response_text, record_traces=0):
    out = {
        'question': state['question_data']['problem'],
        'generated_responses': [response_text],
        'gold_answer': state['question_data']['answer'],
        'too_long': state['too_long'],
        'thinking_steps': state['thinking_steps'],
        'rep_end': state['rep_end'],
        'high_prob': state['high_prob'],
        'low_fold': state.get('low_fold', 0),
        'regular_end': state['regular_end'],
        'af_triggered': state['af_triggered'],
        'probe_tokens': state.get('probe_tokens', 0),
    }
    if record_traces == 1:
        out['prob_trace'] = state.get('prob_trace', [])
    return out


def main():
    args = apply_conformal_config(parse_args())
    if args.record_traces == 1 and str(args.split).lower() == "test":
        print("Error: refusing to record calibration traces on the test split.")
        sys.exit(1)
    args.model_context_len = args.max_len + 8000
    print("Using vLLM LLM object for direct inference (RQ3 conformal pacing, Stage-1 guards kept)")
    print(f"Model path: {args.model_name_or_path}")
    print(f"Dataset: {args.dataset}")
    print(f"Early exit probability threshold: {args.threshold}")
    print(f"Max total generated tokens: {args.max_len}")
    print(f"Thinking phase ratio: {args.think_ratio}")
    print(f"Batch size: {args.batch_size}")
    print(f"Max tokens for probability check phase: {args.prob_check_max_tokens}")
    print(f"2-stage Answer Forcing: af={args.af}, af_reserve_tokens={args.af_reserve_tokens}, af_max_tokens={args.af_max_tokens}")
    print(f"Prefix caching enabled: {bool(args.enable_prefix_caching)}")
    print(f"Split: {args.split}  num_samples: {args.num_samples}  seed: {args.seed}")
    print(
        f"Conformal: use={args.use_conformal} lambda_plus={args.lambda_plus} "
        f"lambda_low={args.lambda_low} t_ref={args.t_ref} beta={args.beta} "
        f"record_traces={args.record_traces}"
    )

    print("\nInitializing vLLM LLM engine...")
    available_gpus = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')
    try:
        llm_engine = LLM(
            model=args.model_name_or_path,
            tensor_parallel_size=len(available_gpus),
            dtype=args.dtype,
            max_model_len=args.model_context_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            trust_remote_code=True,
            enable_prefix_caching=bool(args.enable_prefix_caching),
            # CUDA graph replay aborts Triton on this Windows GPU once a
            # sequence grows past a few thousand tokens.
            enforce_eager=True,
        )
        print("vLLM LLM engine initialized successfully.")

        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=args.trust_remote_code)
        print(f"Successfully loaded tokenizer: {args.model_name_or_path}")
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            else:
                tokenizer.add_special_tokens({'pad_token': '[PAD]'})
                print("Warning: Model has no pad_token or eos_token. Added custom [PAD] token.")

            print(f"Tokenizer using pad_token_id: {tokenizer.pad_token_id}")

    except Exception as e:
        print(f"Failed to initialize vLLM LLM engine or load tokenizer: {e}")
        sys.exit(1)

    sys_prompt = ['Please reason step by step, and put your final answer within \\boxed{}.'][0]
    dataset_path = f'{args.dataset_dir}/{args.dataset}/{args.split}.jsonl'
    try:
        questions_json = read_jsonl(dataset_path)
        if not questions_json:
            print(f"Error: No questions loaded from {dataset_path}.")
            sys.exit(1)
        print(f"Successfully loaded dataset: {dataset_path}, total {len(questions_json)} questions")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        sys.exit(1)

    if args.num_samples > 0 and args.num_samples < len(questions_json):
        questions_json = random.Random(args.seed).sample(questions_json, args.num_samples)
        print(f"Sampled {len(questions_json)} questions (seed={args.seed})")

    run_meta = rq3_run_metadata(args)
    _run_dir, output_file, done_indexes = open_run(args.output_path, run_meta)
    checkpoint = Checkpoint(output_file, run_meta["checkpoint_every"], done_indexes)

    print(f"\nStarting processing, total questions: {len(questions_json)}")
    start_time = time.time()

    questions_state = {}
    last_token_strs = ["</think>"]
    if args.points == 1:
        continue_str = "Wait"
    else:
        continue_str = "Alternatively"

    # Keep answer_prompt_str unchanged for prob_check_gen so start_index=1
    # continues to skip the opening '{' token as in original DEER.
    answer_prompt_str = "\n**Final Answer**\n\\boxed"
    af_suffix = "\n\n**Final Answer:**\n\\boxed{"
    if 'gpqa' in args.dataset:
        answer_prompt_str = "\n**Final Answer**\nI believe the final answer, rather than the option, is \\boxed"
        af_suffix = "\n\n**Final Answer:**\nI believe the final answer, rather than the option, is \\boxed{"

    af_suffix_tokens = len(tokenizer.encode(af_suffix, add_special_tokens=False))
    effective_af_reserve = args.af_reserve_tokens if args.af == 1 else 0
    if args.af == 1 and effective_af_reserve < af_suffix_tokens + args.af_max_tokens:
        print(
            f"Warning: af_reserve_tokens ({effective_af_reserve}) is smaller than "
            f"af_suffix_tokens ({af_suffix_tokens}) + af_max_tokens ({args.af_max_tokens})."
        )

    last_token_ids = []
    for s in last_token_strs:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if ids:
            last_token_ids.extend(ids)
    last_token_ids = list(set(last_token_ids))

    continue_ids = tokenizer.encode(continue_str, add_special_tokens=False)
    if not continue_ids:
        print(f"Warning: Unable to tokenize continue string '{continue_str}'. This may affect logic.")

    generation_stop_tokens = [continue_str] + last_token_strs + [tokenizer.eos_token]
    pred_prob_stop_tokens = [' }', '}\n', '}\n\n', '}.', '}.\n', '}\\', '}}', ')}', ')}.', ')}\n']
    answer_stop_tokens = [tokenizer.eos_token]
    af_stop_tokens = ["\n", tokenizer.eos_token]

    think_limit_tokens = int(args.max_len * args.think_ratio)

    for i, question_data in enumerate(questions_json):
        if i in checkpoint.done:
            continue

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": question_data['problem']}
        ]
        formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        questions_state[i] = {
            'question_data': question_data,
            'state': 'needs_prob_check' if args.no_thinking == 1 else 'needs_thought_chunk',
            'formatted_prompt': formatted_prompt,
            'current_full_sequence': formatted_prompt,
            'generated_thinking_history': "",
            'generated_thinking_last_trun': "nsss, ssssa, wrtt, yyy, sss",
            'generated_answer_history': "",
            'think_closed': False,
            'pred_prob': 0.0,
            'too_long': 0,
            'rep_end': 0,
            'high_prob': 0,
            'low_fold': 0,
            'prev_prob': None,
            'prob_trace': [],
            'probe_tokens': 0,
            'regular_end': 0,
            'af_triggered': 0,
            'thinking_steps': 0,
            'output_dict': {},
            'error_message': None,
            'question_index': i,
        }

    active_questions_indices = list(questions_state.keys())
    already_done = sum(i in checkpoint.done for i in range(len(questions_json)))
    pbar = tqdm(total=len(questions_json), initial=already_done, desc="Processing questions")

    def mark_done(q_idx):
        state = questions_state[q_idx]
        record = state.get('output_dict')
        if record:
            record['index'] = state['question_index']
            checkpoint.add(record)
        if q_idx in active_questions_indices:
            active_questions_indices.remove(q_idx)
            pbar.update(1)

    print("\nRunning a simple test generation...")
    try:
        test_outputs = llm_engine.generate(["Hello, world!"], SamplingParams(max_tokens=10, temperature=args.temperature), use_tqdm=False)
        if test_outputs and test_outputs[0].outputs:
            test_generated_text = test_outputs[0].outputs[0].text
            print(f"Test generation successful. Output: '{test_generated_text.strip()}'")
        else:
            print("Simple test generation failed: LLM generate returned no output.")
    except Exception as e:
        print(f"Simple test generation failed: {e}")

    # Main processing loop
    while active_questions_indices:
        batch_prompts = []
        batch_sampling_params = []
        batch_request_info = []

        current_batch_count = 0
        current_active_indices_for_batching = active_questions_indices[:]

        for q_idx in current_active_indices_for_batching:
            if current_batch_count >= args.batch_size:
                break

            state = questions_state[q_idx]
            if state['state'] in ['finished', 'error']:
                continue

            prompt_for_batch = None
            sampling_params_for_batch = None
            step_type = None

            try:
                current_full_sequence_tokens = tokenizer.encode(state['current_full_sequence'], add_special_tokens=False)
                current_full_sequence_len = len(current_full_sequence_tokens)
                current_generated_thinking_tokens = len(tokenizer.encode(state['generated_thinking_history'], add_special_tokens=False))
                initial_prompt_len = len(tokenizer.encode(state['formatted_prompt'], add_special_tokens=False))

                remaining_context_window = args.model_context_len - current_full_sequence_len
                if state['state'] in ('needs_thought_chunk', 'needs_prob_check') and remaining_context_window <= 0:
                    state['state'] = 'error'
                    state['error_message'] = f"Exceeded model context window limit ({args.model_context_len}). Current sequence length: {current_full_sequence_len}"
                    state['output_dict'] = {
                        'question': state['question_data']['problem'],
                        'generated_responses': [state['generated_thinking_history'] + state['generated_answer_history'] + "\n" + state['error_message']],
                        'gold_answer': state['question_data']['answer'],
                    }
                    print(f"\nQuestion {q_idx}: {state['error_message']}")
                    mark_done(q_idx)
                    continue

                if state['state'] == 'needs_thought_chunk':
                    max_new_tokens_for_thought = min(
                        think_limit_tokens - current_generated_thinking_tokens,
                        remaining_context_window,
                    )
                    if max_new_tokens_for_thought <= 0:
                        state['state'] = 'needs_answer'
                        state['too_long'] = 1
                        print(f"\nQuestion {q_idx}: Reached thinking limit ({current_generated_thinking_tokens}/{think_limit_tokens}). Switching to answer generation.")
                    else:
                        prompt_for_batch = state['current_full_sequence']
                        if state['thinking_steps'] < args.max_judge_steps:
                            sampling_params_for_batch = SamplingParams(
                                max_tokens=max_new_tokens_for_thought,
                                temperature=args.temperature,
                                top_p=args.top_p,
                                stop=generation_stop_tokens,
                            )
                        else:
                            sampling_params_for_batch = SamplingParams(
                                max_tokens=max_new_tokens_for_thought,
                                temperature=args.temperature,
                                top_p=args.top_p,
                                stop=last_token_strs,
                            )
                        step_type = 'think'

                elif state['state'] == 'needs_prob_check':
                    prompt_for_prob_check = state['current_full_sequence'] + answer_prompt_str
                    prob_check_prompt_len = len(tokenizer.encode(prompt_for_prob_check, add_special_tokens=False))
                    required_space_for_prob_check = prob_check_prompt_len + args.prob_check_max_tokens

                    if required_space_for_prob_check > args.model_context_len:
                        state['state'] = 'error'
                        state['error_message'] = f"Probability check generation prompt exceeds context window ({args.model_context_len}). Estimated length: {required_space_for_prob_check}"
                        state['output_dict'] = {
                            'question': state['question_data']['problem'],
                            'generated_responses': [state['generated_thinking_history'] + state['generated_answer_history'] + "\n" + state['error_message']],
                            'gold_answer': state['question_data']['answer'],
                        }
                        print(f"\nQuestion {q_idx}: {state['error_message']}")
                        mark_done(q_idx)
                        continue

                    prompt_for_batch = prompt_for_prob_check
                    sampling_params_for_batch = SamplingParams(
                        max_tokens=args.prob_check_max_tokens,
                        temperature=0.0,  # Greedy decoding for deterministic confidence estimation
                        stop=pred_prob_stop_tokens,
                        logprobs=1,
                    )
                    step_type = 'prob_check_gen'

                # Fall-through allowed from needs_thought_chunk -> needs_answer in the same iteration
                if state['state'] == 'needs_answer':
                    if not state['think_closed']:
                        if state['generated_thinking_history'].rstrip().endswith('</think>'):
                            state['generated_thinking_history'] += '\n\n'
                        else:
                            state['generated_thinking_history'] += '\n</think>\n\n'
                        state['think_closed'] = True

                    final_answer_prompt = state['formatted_prompt'] + state['generated_thinking_history']
                    len_final_answer_prompt = len(tokenizer.encode(final_answer_prompt, add_special_tokens=False))
                    mode, max_new_tokens_answer = compute_answer_budget(
                        total_max_len=args.max_len,
                        model_context_len=args.model_context_len,
                        initial_prompt_len=initial_prompt_len,
                        answer_prompt_len=len_final_answer_prompt,
                        af_enabled=(args.af == 1),
                        af_reserve_tokens=effective_af_reserve,
                        af_suffix_tokens=af_suffix_tokens,
                    )

                    if mode == 'skip':
                        state['state'] = 'error'
                        state['output_dict'] = build_output_dict(
                            state,
                            state['generated_thinking_history'] + "\nSkipped answer generation due to length limit.",
                            args.record_traces,
                        )
                        print(f"\nQuestion {q_idx}: Skipped answer generation due to length limit.")
                        mark_done(q_idx)
                        continue
                    elif mode == 'answer_forcing':
                        state['state'] = 'answer_forcing'
                    else:
                        prompt_for_batch = final_answer_prompt
                        sampling_params_for_batch = SamplingParams(
                            max_tokens=max_new_tokens_answer,
                            temperature=args.temperature,
                            stop=answer_stop_tokens,
                            top_p=args.top_p,
                        )
                        step_type = 'answer'

                # Fall-through allowed from needs_answer -> answer_forcing in the same iteration
                if state['state'] == 'answer_forcing':
                    af_prompt = (
                        state['formatted_prompt']
                        + state['generated_thinking_history']
                        + state['generated_answer_history']
                        + af_suffix
                    )
                    af_prompt_len = len(tokenizer.encode(af_prompt, add_special_tokens=False))
                    af_budget = compute_af_budget(
                        total_max_len=args.max_len,
                        model_context_len=args.model_context_len,
                        initial_prompt_len=initial_prompt_len,
                        af_prompt_len=af_prompt_len,
                        af_max_tokens=args.af_max_tokens,
                    )

                    if af_budget <= 0:
                        state['current_full_sequence'] = (
                            state['formatted_prompt']
                            + state['generated_thinking_history']
                            + state['generated_answer_history']
                        )
                        state['state'] = 'finished'
                        final_response_text = state['generated_thinking_history'] + state['generated_answer_history']
                        state['output_dict'] = build_output_dict(state, final_response_text, args.record_traces)
                        print(f"\nQuestion {q_idx}: Skipped answer forcing due to token/context limit; saving existing answer.")
                        mark_done(q_idx)
                        continue

                    state['af_triggered'] = 1
                    prompt_for_batch = af_prompt
                    sampling_params_for_batch = SamplingParams(
                        max_tokens=af_budget,
                        temperature=0.0,
                        stop=af_stop_tokens,
                    )
                    step_type = 'answer_exit'

                if prompt_for_batch is None:
                    state['state'] = 'error'
                    state['error_message'] = f"Internal error: No prompt generated for state {state['state']}."
                    state['output_dict'] = {
                        'question': state['question_data']['problem'],
                        'generated_responses': [state['generated_thinking_history'] + state['generated_answer_history'] + "\n" + state['error_message']],
                        'gold_answer': state['question_data']['answer'],
                    }
                    print(f"\nQuestion {q_idx}: {state['error_message']}")
                    mark_done(q_idx)
                    continue

                batch_prompts.append(prompt_for_batch)
                batch_sampling_params.append(sampling_params_for_batch)
                batch_request_info.append((q_idx, step_type))
                current_batch_count += 1

            except Exception as e:
                state['state'] = 'error'
                state['error_message'] = f"Error preparing batch request for state '{state['state']}': {e}"
                state['output_dict'] = {
                    'question': state['question_data']['problem'],
                    'generated_responses': [state['generated_thinking_history'] + state['generated_answer_history'] + "\n" + state['error_message']],
                    'gold_answer': state['question_data']['answer'],
                }
                print(f"\nQuestion {q_idx}: {state['error_message']}")
                mark_done(q_idx)

        if not batch_prompts:
            all_stuck = True
            for q_idx in active_questions_indices:
                if questions_state[q_idx]['state'] not in ['finished', 'error']:
                    all_stuck = False
                    break
            if all_stuck:
                print("Warning: Batch generated no requests. All remaining questions are completed or in error state.")
                break
            else:
                print("Error: Active questions remain but no batch requests generated. Possible logic error.")
                for q_idx in list(active_questions_indices):
                    state = questions_state[q_idx]
                    if state['state'] not in ['finished', 'error']:
                        state['state'] = 'error'
                        state['error_message'] = "Processing aborted: Unable to generate request in batch loop."
                        state['output_dict'] = {
                            'question': state['question_data']['problem'],
                            'generated_responses': [state['generated_thinking_history'] + state['generated_answer_history'] + "\n" + state['error_message']],
                            'gold_answer': state['question_data']['answer'],
                        }
                        print(f"\nQuestion {q_idx}: Marked as error due to processing abort.")
                        mark_done(q_idx)
                break

        batch_outputs = llm_engine.generate(batch_prompts, batch_sampling_params, use_tqdm=False)

        # --- Process batch outputs ---
        for i, output in enumerate(batch_outputs):
            q_idx, step_type = batch_request_info[i]
            state = questions_state[q_idx]

            if state['state'] in ['finished', 'error']:
                continue

            try:
                if not output.outputs:
                    error_msg = f"vLLM returned empty output for request {output.request_id} (question {q_idx}, step {step_type})."
                    if hasattr(output, 'error') and output.error:
                        error_msg += f" vLLM error: {output.error}"
                    raise ValueError(error_msg)

                completion_output = output.outputs[0]
                generated_text = completion_output.text
                generated_ids = completion_output.token_ids
                last_token_id = generated_ids[-1] if generated_ids else None

                if step_type == 'think':
                    rep = seq_rep_n(state['generated_thinking_last_trun'], generated_text, state['rep_end'])
                    state['rep_end'] = rep

                    if state['rep_end'] >= 3 and args.rep == 1:
                        state['state'] = 'needs_answer'
                        state['generated_thinking_history'] += generated_text
                        state['current_full_sequence'] = state['formatted_prompt'] + state['generated_thinking_history']
                    elif last_token_id in last_token_ids:
                        state['state'] = 'needs_answer'
                        state['generated_thinking_history'] += generated_text
                        state['current_full_sequence'] = state['formatted_prompt'] + state['generated_thinking_history']
                        state['regular_end'] = 1
                    else:
                        state['generated_thinking_history'] += generated_text
                        state['generated_thinking_last_trun'] = generated_text
                        state['current_full_sequence'] = state['formatted_prompt'] + state['generated_thinking_history']
                        state['state'] = 'needs_prob_check'
                        state['thinking_steps'] += 1

                elif step_type == 'prob_check_gen':
                    state['probe_tokens'] += len(generated_ids or [])
                    if completion_output.logprobs:
                        state['pred_prob'] = calculate_average_max_prob_from_logprobs(completion_output.logprobs, args.policy)
                    else:
                        print(f"Warning: No logprobs returned for prob_check_gen for question {q_idx}. Setting pred_prob to 0.0.")
                        state['pred_prob'] = 0.0

                    current_generated_thinking_tokens = len(tokenizer.encode(state['generated_thinking_history'], add_special_tokens=False))
                    thinking_limit_reached = current_generated_thinking_tokens >= think_limit_tokens - 50

                    if args.record_traces == 1:
                        state['prob_trace'].append({
                            'step': state['thinking_steps'],
                            'thinking_tokens': current_generated_thinking_tokens,
                            'pred_prob': state['pred_prob'],
                            'trial_text': completion_output.text,
                        })

                    if args.use_conformal == 1:
                        if thinking_limit_reached:
                            state['state'] = 'needs_answer'
                            state['too_long'] = 1
                            print(f"\nQuestion {q_idx}: Actually reached thinking limit ({current_generated_thinking_tokens}/{think_limit_tokens}). Switching to answer phase.")
                        else:
                            step_k = state['thinking_steps'] if state['thinking_steps'] > 0 else 1
                            decision = decide_corridor_exit(
                                step_k,
                                current_generated_thinking_tokens,
                                state['pred_prob'],
                                state['prev_prob'],
                                args.lambda_plus,
                                args.lambda_low,
                                args.t_ref,
                                args.beta,
                            )
                            if decision == 'high_prob':
                                state['high_prob'] = 1
                                state['state'] = 'needs_answer'
                                print(f"\nQuestion {q_idx}: Conformal accept ({state['pred_prob']:.4f} >= {args.lambda_plus}). Switching to answer phase.")
                            elif decision == 'low_fold':
                                state['low_fold'] = 1
                                state['state'] = 'needs_answer'
                                print(f"\nQuestion {q_idx}: Conformal low fold ({state['pred_prob']:.4f}). Switching to answer phase.")
                            else:
                                state['state'] = 'needs_thought_chunk'
                                if not state['current_full_sequence'].strip().endswith(continue_str) and state['thinking_steps'] != 0:
                                    state['current_full_sequence'] += continue_str
                                    state['generated_thinking_history'] += continue_str
                                print(f"\nQuestion {q_idx}: Corridor continue ({state['pred_prob']:.4f}), thinking history length ({current_generated_thinking_tokens}/{think_limit_tokens}). Appending '{continue_str}' and continuing thinking.")
                    elif state['pred_prob'] > args.threshold or thinking_limit_reached:
                        state['state'] = 'needs_answer'
                        if thinking_limit_reached:
                            print(f"\nQuestion {q_idx}: Actually reached thinking limit ({current_generated_thinking_tokens}/{think_limit_tokens}). Switching to answer phase.")
                            state['too_long'] = 1
                        else:
                            print(f"\nQuestion {q_idx}: Reached early exit threshold ({state['pred_prob']:.4f} > {args.threshold}). Switching to answer phase.")
                            state['high_prob'] = 1
                    else:
                        state['state'] = 'needs_thought_chunk'
                        if not state['current_full_sequence'].strip().endswith(continue_str) and state['thinking_steps'] != 0:
                            state['current_full_sequence'] += continue_str
                            state['generated_thinking_history'] += continue_str
                        print(f"\nQuestion {q_idx}: Early exit threshold not reached ({state['pred_prob']:.4f} <= {args.threshold}), thinking history length ({current_generated_thinking_tokens}/{think_limit_tokens}). Appending '{continue_str}' and continuing thinking.")
                    state['prev_prob'] = state['pred_prob']

                elif step_type == 'answer':
                    state['generated_answer_history'] += generated_text
                    state['current_full_sequence'] = (
                        state['formatted_prompt']
                        + state['generated_thinking_history']
                        + state['generated_answer_history']
                    )
                    if args.af == 1 and not has_complete_boxed(state['generated_answer_history']):
                        state['state'] = 'answer_forcing'
                    else:
                        state['state'] = 'finished'
                        final_response_text = state['generated_thinking_history'] + state['generated_answer_history']
                        state['output_dict'] = build_output_dict(state, final_response_text, args.record_traces)
                        mark_done(q_idx)

                elif step_type == 'answer_exit':
                    state['probe_tokens'] += len(generated_ids or [])
                    closed_tail = close_unbalanced_boxed_tail(generated_text)
                    if closed_tail:
                        state['generated_answer_history'] += af_suffix + closed_tail
                    state['current_full_sequence'] = (
                        state['formatted_prompt']
                        + state['generated_thinking_history']
                        + state['generated_answer_history']
                    )
                    state['state'] = 'finished'
                    final_response_text = state['generated_thinking_history'] + state['generated_answer_history']
                    state['output_dict'] = build_output_dict(state, final_response_text, args.record_traces)
                    mark_done(q_idx)

            except Exception as e:
                print(f"\nError processing batch results for question {q_idx} step '{step_type}': {e}")
                state['state'] = 'error'
                state['error_message'] = f"Error processing batch results for step '{step_type}': {e}"
                state['output_dict'] = {
                    'question': state['question_data']['problem'],
                    'generated_responses': [state['generated_thinking_history'] + state['generated_answer_history'] + "\nError: " + state['error_message']],
                    'gold_answer': state['question_data']['answer'],
                }
                mark_done(q_idx)

    pbar.close()
    checkpoint.flush()

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Evaluation completed! Attempted to process {len(questions_json)} questions in total, successfully recorded {len(checkpoint.done)} results, took {elapsed_time:.2f} seconds")
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    # set_seeds(42)
    main()
