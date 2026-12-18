"""Shared IO, metadata, and mode maps for proposed_method runners."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROPOSED = Path(__file__).resolve().parent
SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

MODES = (
    "m0",
    "m0_af",
    "m1",
    "m2",
    "m3",
    "m4",
    "m5",
    "m1_m2",
    "m3_m4",
    "full",
    "loo_no_m1",
    "loo_no_m2",
    "loo_no_m3",
    "loo_no_m4",
)

ACTIVE_DETECTORS = {
    "m0": set(),
    "m0_af": set(),
    "m1": {"m1"},
    "m2": {"m2"},
    "m3": {"m3"},
    "m4": {"m4"},
    "m5": {"m5"},
    "m1_m2": {"m1", "m2"},
    "m3_m4": {"m3", "m4"},
    "full": {"m1", "m2", "m3", "m4"},
    "loo_no_m1": {"m2", "m3", "m4"},
    "loo_no_m2": {"m1", "m3", "m4"},
    "loo_no_m3": {"m1", "m2", "m4"},
    "loo_no_m4": {"m1", "m2", "m3"},
}

MATCH_KEYS = (
    "script",
    "model",
    "dataset",
    "split",
    "num_samples",
    "seed",
    "mode",
    "max_generated_tokens",
    "temperature",
    "top_p",
    "think_ratio",
    "max_judge_steps",
    "block_tokens",
    "af",
    "w_ref",
    "lambda_plus",
    "lambda_low",
    "ngram_n",
    "ngram_overlap_thr",
    "loop_cycles_stop",
    "m1_action",
    "m1_nudge_str",
    "oscillation_hits_stop",
)

M3_MATCH_KEYS = (
    "repetition_hits_stop",
    "m3_min_think_tokens",
)

TECD_MATCH_KEYS = (
    "tecd_alpha",
    "tecd_gamma",
    "tecd_delta_min",
    "tecd_t_min",
    "tecd_w_max",
    "tecd_m_stag",
    "tecd_tau_vol",
    "tecd_b_max",
    "tecd_atp_cues",
)


def git_commit():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return None


def model_name(path: str) -> str:
    return os.path.basename(os.path.normpath(path))


def read_jsonl(path):
    data = []
    path = Path(path)
    if not path.exists():
        return data
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def load_questions(dataset_dir, dataset, split):
    path = Path(dataset_dir) / dataset / f"{split}.jsonl"
    rows = read_jsonl(path)
    for row in rows:
        if "problem" not in row:
            row["problem"] = row.get("question") or row.get("Question") or ""
        if "answer" not in row:
            row["answer"] = row.get("gold_answer") or row.get("final_answer") or ""
    return rows, str(path)


def needs_probe(mode: str) -> bool:
    return bool(ACTIVE_DETECTORS.get(mode, set()) & {"m3", "m4", "m5"})


def needs_logprobs(mode: str) -> bool:
    return bool(ACTIVE_DETECTORS.get(mode, set()) & {"m4", "m5"})


def needs_think_logprobs(mode: str) -> bool:
    return "m5" in ACTIVE_DETECTORS.get(mode, set())


def uses_crc(mode: str) -> bool:
    return "m4" in ACTIVE_DETECTORS.get(mode, set())


def _match_view(meta):
    view = {k: meta.get(k) for k in MATCH_KEYS}
    active = ACTIVE_DETECTORS.get(meta.get("mode"), set())
    if "m3" in active:
        for k in M3_MATCH_KEYS:
            view[k] = meta.get(k)
    if "m5" in active:
        for k in TECD_MATCH_KEYS:
            view[k] = meta.get(k)
    return view


def run_id(meta):
    blob = json.dumps(_match_view(meta), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def read_done_indexes(path):
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "index" in item:
                done.add(item["index"])
    return done


def default_detector_params():
    return {
        "ngram_n": 15,
        "ngram_overlap_thr": 0.60,
        "loop_cycles_stop": 2,
        "m1_action": "direct_af",
        "m1_nudge_str": "\nStop circular thinking. Think differently.\n",
        "oscillation_weight": 0.8,
        "oscillation_hits_stop": 2,
        "repetition_hits_stop": 3,
        "m3_min_think_tokens": 512,
        "conf_geo_weight": 0.7,
        "conf_min_weight": 0.3,
        "drift_scale": 0.5,
        "w_ref_floor": 300,
        "tecd_alpha": 0.30,
        "tecd_gamma": 1.0,
        "tecd_delta_min": 0.01,
        "tecd_t_min": 512,
        "tecd_w_max": 512.0,
        "tecd_m_stag": 3,
        "tecd_tau_vol": 0.08,
        "tecd_b_max": None,
        "tecd_atp_cues": "Wait,Alternatively",
    }


def build_metadata(args, script):
    mode = args.mode
    model = model_name(args.model_name_or_path)
    chunking = {
        "strategy": "none" if mode in ("m0", "m0_af") else "hybrid_wait_plus_block",
        "cue": getattr(args, "tecd_atp_cues", "Wait,Alternatively") if mode == "m5" else "Wait",
        "max_judge_steps": getattr(args, "max_judge_steps", 10),
        "block_tokens": getattr(args, "block_tokens", 512),
    }
    generation = {
        "max_tokens": args.max_len,
        "think_ratio": getattr(args, "think_ratio", 1.0),
        "temperature": args.temperature,
        "top_p": getattr(args, "top_p", 1.0),
        "af": args.af,
        "af_reserve_tokens": getattr(args, "af_reserve_tokens", 64),
        "af_max_tokens": getattr(args, "af_max_tokens", 32),
        "prob_check_max_tokens": getattr(args, "prob_check_max_tokens", 20),
    }
    detectors = default_detector_params()
    detectors.update(
        {
            "ngram_n": getattr(args, "ngram_n", 15),
            "ngram_overlap_thr": getattr(args, "ngram_overlap_thr", 0.60),
            "loop_cycles_stop": getattr(args, "loop_cycles_stop", 2),
            "m1_action": getattr(args, "m1_action", "direct_af"),
            "m1_nudge_str": getattr(
                args, "m1_nudge_str", "\nStop circular thinking. Think differently.\n"
            ),
            "oscillation_hits_stop": getattr(args, "oscillation_hits_stop", 2),
            "repetition_hits_stop": getattr(args, "repetition_hits_stop", 3),
            "m3_min_think_tokens": getattr(args, "m3_min_think_tokens", 512),
            "tecd_alpha": getattr(args, "tecd_alpha", 0.30),
            "tecd_gamma": getattr(args, "tecd_gamma", 1.0),
            "tecd_delta_min": getattr(args, "tecd_delta_min", 0.01),
            "tecd_t_min": getattr(args, "tecd_t_min", 512),
            "tecd_w_max": getattr(args, "tecd_w_max", 512.0),
            "tecd_m_stag": getattr(args, "tecd_m_stag", 3),
            "tecd_tau_vol": getattr(args, "tecd_tau_vol", 0.08),
            "tecd_b_max": getattr(args, "tecd_b_max", None),
            "tecd_atp_cues": getattr(args, "tecd_atp_cues", "Wait,Alternatively"),
            "active": sorted(ACTIVE_DETECTORS.get(mode, set())),
        }
    )
    calibration = {
        "conformal_config": getattr(args, "conformal_config", "") or None,
        "lambda_plus": getattr(args, "lambda_plus", None),
        "lambda_low": getattr(args, "lambda_low", None),
        "w_ref": getattr(args, "w_ref", None),
        "beta": getattr(args, "beta", 1.5),
        "eps_plus": getattr(args, "eps_plus", 0.03),
        "eps_minus": getattr(args, "eps_minus", 0.02),
        "delta_margin": getattr(args, "delta_margin", 0.20),
    }
    meta = {
        "script": script,
        "model": model,
        "model_path": os.path.abspath(args.model_name_or_path),
        "dtype": getattr(args, "dtype", "bfloat16"),
        "max_model_len": getattr(args, "model_context_len", None),
        "gpu_memory_utilization": getattr(args, "gpu_memory_utilization", 0.9),
        "dataset": args.dataset,
        "dataset_path": getattr(args, "dataset_path", None),
        "split": args.split,
        "num_samples": args.num_samples,
        "seed": args.seed,
        "mode": mode,
        "max_generated_tokens": args.max_len,
        "temperature": args.temperature,
        "top_p": getattr(args, "top_p", 1.0),
        "think_ratio": getattr(args, "think_ratio", 1.0),
        "max_judge_steps": getattr(args, "max_judge_steps", 10),
        "block_tokens": getattr(args, "block_tokens", 512),
        "af": args.af,
        "w_ref": getattr(args, "w_ref", None),
        "lambda_plus": getattr(args, "lambda_plus", None),
        "lambda_low": getattr(args, "lambda_low", None),
        "ngram_n": detectors["ngram_n"],
        "ngram_overlap_thr": detectors["ngram_overlap_thr"],
        "loop_cycles_stop": detectors["loop_cycles_stop"],
        "m1_action": detectors["m1_action"],
        "m1_nudge_str": detectors["m1_nudge_str"],
        "oscillation_hits_stop": detectors["oscillation_hits_stop"],
        "repetition_hits_stop": detectors["repetition_hits_stop"],
        "m3_min_think_tokens": detectors["m3_min_think_tokens"],
        "tecd_alpha": detectors["tecd_alpha"],
        "tecd_gamma": detectors["tecd_gamma"],
        "tecd_delta_min": detectors["tecd_delta_min"],
        "tecd_t_min": detectors["tecd_t_min"],
        "tecd_w_max": detectors["tecd_w_max"],
        "tecd_m_stag": detectors["tecd_m_stag"],
        "tecd_tau_vol": detectors["tecd_tau_vol"],
        "tecd_b_max": detectors["tecd_b_max"],
        "tecd_atp_cues": detectors["tecd_atp_cues"],
        "chunking": chunking,
        "generation": generation,
        "detector_params": detectors,
        "calibration": calibration,
        "record_traces": getattr(args, "record_traces", 0),
        "git_commit": git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "batch_size": getattr(args, "batch_size", 1),
        "checkpoint_every": getattr(args, "batch_size", 1),
        "enable_prefix_caching": getattr(args, "enable_prefix_caching", 1),
    }
    meta["run_id"] = run_id(meta)
    return publish_metadata(meta)


def publish_metadata(full):
    """Drop knobs this mode never reads. run_id stays the hash of the full match view."""
    mode = full.get("mode")
    active = ACTIVE_DETECTORS.get(mode, set())
    generation = full.get("generation") or {}
    keep = [
        "script",
        "model",
        "model_path",
        "dtype",
        "max_model_len",
        "gpu_memory_utilization",
        "dataset",
        "dataset_path",
        "split",
        "num_samples",
        "seed",
        "mode",
        "max_generated_tokens",
        "temperature",
        "top_p",
        "batch_size",
        "checkpoint_every",
        "enable_prefix_caching",
        "record_traces",
        "git_commit",
        "timestamp_utc",
        "run_id",
        "elapsed_sec",
        "n_done",
        "af",
    ]
    gen = {
        "max_tokens": generation.get("max_tokens"),
        "temperature": generation.get("temperature"),
        "top_p": generation.get("top_p"),
        "af": generation.get("af"),
    }
    extra = {}
    if mode not in ("m0", "m0_af"):
        keep += ["think_ratio", "max_judge_steps", "block_tokens"]
        if "m5" not in active:
            keep.append("w_ref")
        gen["think_ratio"] = generation.get("think_ratio")
        chunking = full.get("chunking") or {}
        extra["chunking"] = {
            "strategy": chunking.get("strategy"),
            "cue": chunking.get("cue"),
            "max_judge_steps": chunking.get("max_judge_steps"),
            "block_tokens": chunking.get("block_tokens"),
        }
        if "m1" in active:
            keep += ["ngram_n", "ngram_overlap_thr", "loop_cycles_stop", "m1_action"]
            if full.get("m1_action") == "nudge_then_af":
                keep.append("m1_nudge_str")
        if active & {"m3", "m4", "m5"}:
            gen["prob_check_max_tokens"] = generation.get("prob_check_max_tokens")
        if "m3" in active:
            keep += ["oscillation_hits_stop", "repetition_hits_stop", "m3_min_think_tokens"]
        if "m4" in active:
            keep += ["lambda_plus", "lambda_low"]
            calibration = full.get("calibration") or {}
            extra["calibration"] = {
                "conformal_config": calibration.get("conformal_config"),
                "lambda_plus": calibration.get("lambda_plus"),
                "lambda_low": calibration.get("lambda_low"),
                "w_ref": calibration.get("w_ref"),
                "beta": calibration.get("beta"),
            }
        if "m5" in active:
            keep += list(TECD_MATCH_KEYS)
    if gen.get("af"):
        gen["af_reserve_tokens"] = generation.get("af_reserve_tokens")
        gen["af_max_tokens"] = generation.get("af_max_tokens")
    out = {key: full[key] for key in keep if key in full}
    out["generation"] = gen
    out.update(extra)
    return out


def open_run(output_root, metadata):
    output_root = os.path.abspath(output_root)
    os.makedirs(output_root, exist_ok=True)
    want_id = metadata.get("run_id")
    for dirpath, _dirnames, filenames in os.walk(output_root):
        if "metadata.json" not in filenames:
            continue
        meta_path = os.path.join(dirpath, "metadata.json")
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if want_id and saved.get("run_id") == want_id:
            results_path = os.path.join(dirpath, "results.jsonl")
            done = read_done_indexes(results_path)
            print(f"Resuming {results_path} ({len(done)} questions already saved)")
            return dirpath, results_path, done

    run_dir = os.path.join(
        output_root,
        metadata["model"],
        metadata["dataset"],
        metadata["mode"],
        metadata["run_id"],
    )
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
        f.write("\n")
    results_path = os.path.join(run_dir, "results.jsonl")
    print(f"New run {run_dir}")
    return run_dir, results_path, set()


class Checkpoint:
    def __init__(self, path, every, done=None):
        self.path = path
        self.every = max(1, int(every))
        self.buf = []
        self.done = set(done) if done is not None else read_done_indexes(path)

    def add(self, record):
        index = record.get("index")
        if index in self.done:
            return
        self.buf.append(record)
        self.done.add(index)
        if len(self.buf) >= self.every:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            for item in self.buf:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.buf.clear()


def apply_conformal_file(args):
    cfg = {}
    path = getattr(args, "conformal_config", "") or ""
    if path:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    if getattr(args, "lambda_plus", None) is None:
        args.lambda_plus = float(cfg.get("lambda_plus", 0.95))
    if getattr(args, "lambda_low", None) is None:
        args.lambda_low = float(cfg.get("lambda_low", 0.0))
    if getattr(args, "w_ref", None) is None:
        args.w_ref = float(cfg.get("w_ref", cfg.get("t_ref", 300)))
    if getattr(args, "beta", None) is None:
        args.beta = float(cfg.get("beta", 1.5))
    args.lambda_plus = float(args.lambda_plus)
    args.lambda_low = float(args.lambda_low)
    args.w_ref = float(args.w_ref)
    args.beta = float(args.beta)
    return args
