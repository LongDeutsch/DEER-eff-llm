import hashlib
import json
import os

# These fields decide whether a rerun continues an existing results.jsonl.
# batch_size and checkpoint_every only control how often lines are flushed.
MATCH_KEYS = (
    "script",
    "model",
    "dataset",
    "threshold",
    "think_ratio",
    "max_generated_tokens",
    "temperature",
    "top_p",
    "policy",
    "points",
    "no_thinking",
    "dtype",
    "run_time",
    "rep",
    "af",
    "max_judge_steps",
    "prob_check_max_tokens",
)

# Extra keys included in metadata matching only when present, preserving
# identical run IDs for legacy scripts that do not define these options.
OPTIONAL_MATCH_KEYS = (
    "af_reserve_tokens",
    "af_max_tokens",
    "enable_prefix_caching",
    "mode",
)


def generation_metadata(args, script):
    model = os.path.basename(os.path.normpath(args.model_name_or_path))
    meta = {
        "script": script,
        "model": model,
        "dataset": args.dataset,
        "threshold": args.threshold,
        "think_ratio": args.think_ratio,
        "max_generated_tokens": args.max_len,
    }
    if script == "vanilla_deer.py":
        meta.update({
            "temperature": 0.0,
            "dtype": "bfloat16",
            "batch_size": 1,
            "checkpoint_every": 1,
        })
        return meta
    meta.update({
        "temperature": args.temperature,
        "top_p": args.top_p,
        "policy": args.policy,
        "points": args.points,
        "no_thinking": args.no_thinking,
        "dtype": args.dtype,
        "run_time": args.run_time,
        "rep": args.rep,
        "af": args.af,
        "max_judge_steps": args.max_judge_steps,
        "prob_check_max_tokens": args.prob_check_max_tokens,
        "batch_size": args.batch_size,
        "checkpoint_every": args.batch_size,
    })
    for key in OPTIONAL_MATCH_KEYS:
        if hasattr(args, key):
            meta[key] = getattr(args, key)
    mode = meta.get("mode") or os.environ.get("DEER_RUN_MODE", "").strip()
    if mode:
        meta["mode"] = mode
        meta.setdefault("split", "test")
        meta.setdefault("seed", 42)
    return meta


def _match_view(metadata):
    view = {key: metadata.get(key) for key in MATCH_KEYS}
    for key in OPTIONAL_MATCH_KEYS:
        if key in metadata:
            view[key] = metadata[key]
    return view


def _run_id(metadata):
    blob = json.dumps(_match_view(metadata), sort_keys=True, ensure_ascii=False)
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


def open_run(output_root, metadata):
    """Find a saved run with the same parameters, or create a new folder."""
    output_root = os.path.abspath(output_root)
    os.makedirs(output_root, exist_ok=True)
    want = _match_view(metadata)
    for dirpath, _dirnames, filenames in os.walk(output_root):
        if "metadata.json" not in filenames:
            continue
        meta_path = os.path.join(dirpath, "metadata.json")
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if _match_view(saved) == want:
            results_path = os.path.join(dirpath, "results.jsonl")
            done = read_done_indexes(results_path)
            print(f"Resuming {results_path} ({len(done)} questions already saved)")
            return dirpath, results_path, done

    rid = _run_id(metadata)
    if metadata.get("mode"):
        metadata["run_id"] = rid
        run_dir = os.path.join(output_root, metadata["model"], metadata["dataset"], metadata["mode"], rid)
    else:
        run_dir = os.path.join(output_root, metadata["model"], metadata["dataset"], rid)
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
