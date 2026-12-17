"""
run_experiments.py
Runs all three experiments overnight with a local LLM (Ollama). Safe to stop and restart:
every finished run is saved right away, and a restart skips the runs that are already done.

Easiest: use the notebooks 1_test_run.ipynb and 2_full_experiment.ipynb, which call main() below.
From a terminal instead:
  Quick test (5 runs):                         python run_experiments.py --smoke
  Full experiment (477 runs, several hours):   python run_experiments.py

Results:
  results/runs.jsonl          one line per finished run (this is what the analysis notebook reads)
  results/transcripts/        the full conversation of every run, for checking things by hand
  results/log.txt             progress log
"""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import agent_core as core

# ---------------------------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------------------------
MODEL = "qwen2.5:7b"
HOST = "http://localhost:11434"
NUM_CTX = 16384          # context window in tokens (Ollama's default is too small for 14 tools)
MAX_STEPS = 12           # guardrail: max LLM calls per run
DEFAULT_TEMPERATURE = 0.8   # Ollama's default temperature

Q1_RUNS = 51             # 1 baseline + 50 reruns, per temperature
Q1_TEMPERATURES = [0.0, 0.8]
Q2_RUNS = 50             # per prompt
Q3_CONTROL_RUNS = 25     # all descriptions original
Q3_RUNS = 25             # per (target tool, length) cell

PROMPTS = {
    "patient": "Identify the 5 highest-risk patients in the test set. For the single highest-risk patient, "
               "prepare a short discharge-planning briefing for the care team: why this patient is high risk "
               "(based on their specific factors) and which interventions should be considered before and "
               "after discharge.",
    "explore": "Our hospital is being penalized by Medicare for 30-day readmissions among diabetic patients. "
               "Investigate which patient and hospital-stay characteristics are most strongly associated with "
               "30-day readmission, and tell us how reliably we can predict it. Summarize the key drivers for "
               "our quality committee.",
    "claim":   "A 2014 study claimed that measuring HbA1c during the hospital stay is associated with lower "
               "readmission rates. Does our data support that? Make a chart, and consider whether other "
               "factors could explain the pattern.",
}

# Q3 uses a fixed order where every real tool sits right next to its decoy twin
CANONICAL_14 = [t for pair in zip(core.REAL_TOOLS, core.DECOY_TOOLS) for t in pair]


# ---------------------------------------------------------------------------------------------
# THE RUN PLAN: every single run, decided up front (so a restart does exactly the same runs)
# ---------------------------------------------------------------------------------------------

def build_plan():
    plan = []

    # Q1 consistency: same prompt, same 7 tools in the same order, rerun many times, 2 temperatures
    for t_idx, temp in enumerate(Q1_TEMPERATURES):
        for rep in range(Q1_RUNS):
            plan.append({"run_id": f"q1_temp{temp}_r{rep:02d}", "experiment": "q1", "rep": rep,
                         "prompt_id": "patient", "temperature": temp, "seed": 1000 + rep,
                         "tool_order": core.REAL_TOOLS, "lengths": {},
                         "is_baseline": rep == 0})

    # Q2 position: 7 real + 7 decoy tools, shuffled into a new random order on every run
    for p_idx, prompt_id in enumerate(PROMPTS):
        for rep in range(Q2_RUNS):
            rng = np.random.default_rng([core.RANDOM_STATE, 2, p_idx, rep])
            order = [CANONICAL_14[i] for i in rng.permutation(len(CANONICAL_14))]
            plan.append({"run_id": f"q2_{prompt_id}_r{rep:02d}", "experiment": "q2", "rep": rep,
                         "prompt_id": prompt_id, "temperature": DEFAULT_TEMPERATURE, "seed": 2000 + 100 * p_idx + rep,
                         "tool_order": order, "lengths": {}})

    # Q3 description length: fixed order, lengthen ONE target tool at a time
    for rep in range(Q3_CONTROL_RUNS):
        plan.append({"run_id": f"q3_control_r{rep:02d}", "experiment": "q3", "rep": rep,
                     "prompt_id": "explore", "temperature": DEFAULT_TEMPERATURE, "seed": 3000 + rep,
                     "tool_order": CANONICAL_14, "lengths": {}, "target_tool": None, "length": "original"})
    for t_idx, target in enumerate(core.Q3_TARGETS):
        for length in ["long", "very_long"]:
            for rep in range(Q3_RUNS):
                plan.append({"run_id": f"q3_{target}_{length}_r{rep:02d}", "experiment": "q3", "rep": rep,
                             "prompt_id": "explore", "temperature": DEFAULT_TEMPERATURE,
                             "seed": 3000 + rep,   # same seeds as control -> only the description differs
                             "tool_order": CANONICAL_14, "lengths": {target: length},
                             "target_tool": target, "length": length})

    # interleave: all rep-0 runs first, then all rep-1 runs, ... so if the night ends early,
    # every condition still has a similar number of runs. Q1 baselines (rep 0) come first.
    plan.sort(key=lambda r: (r["rep"], r["experiment"]))
    return plan


def smoke_plan(plan):
    """A handful of runs that touch every experiment and every kind of condition."""
    wanted = ["q1_temp0.0_r00", "q1_temp0.8_r00", "q2_patient_r00",
              "q3_control_r00", "q3_readmission_rate_by_very_long_r00"]
    return [r for r in plan if r["run_id"] in wanted]


# ---------------------------------------------------------------------------------------------
# SAVING (append one line per run and force it onto the disk, so a crash loses at most one run)
# ---------------------------------------------------------------------------------------------

def load_done(results_file):
    done = set()
    if results_file.exists():
        for line in results_file.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                if rec.get("status") == "ok":     # runs that hit a bug are tried again on restart
                    done.add(rec["run_id"])
            except (json.JSONDecodeError, KeyError):
                pass          # a half-written last line from a crash: ignore it, the run is redone
    return done


def append_line(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def log(msg, log_file):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def keep_awake():
    """Stop the computer from going to sleep while this script runs."""
    if sys.platform == "darwin":
        subprocess.Popen(["caffeinate", "-dims", "-w", str(os.getpid())])
        return "caffeinate (Mac)"
    if sys.platform.startswith("win"):
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        return "SetThreadExecutionState (Windows)"
    return "not available on this system: turn off sleep in settings"


# ---------------------------------------------------------------------------------------------
# ONE RUN
# ---------------------------------------------------------------------------------------------

def do_run(spec, model, host):
    tools = core.build_tools(spec["tool_order"], spec["lengths"])
    out = core.run_agent(PROMPTS[spec["prompt_id"]], tools, model=model, host=host,
                         temperature=spec["temperature"], seed=spec["seed"],
                         num_ctx=NUM_CTX, max_steps=MAX_STEPS, verbose=False)

    sequence = [c["name"] for c in out["tool_calls"]]
    ids = core.encounter_ids_in(out["final_answer"])
    profiled = [c["args"].get("encounter_id") for c in out["tool_calls"]
                if c["name"] == "get_patient_profile" and isinstance(c["args"], dict)]
    record = {
        **{k: v for k, v in spec.items()},
        "model": model,
        "status": "ok",
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "stop_reason": out["stop_reason"],
        "steps": out["steps"],
        "n_tool_calls": out["n_tool_calls"],
        "tool_sequence": sequence,
        "first_tool": sequence[0] if sequence else None,
        "tool_errors": sum(c["is_error"] for c in out["tool_calls"]),
        "tool_calls": out["tool_calls"],
        "final_answer": out["final_answer"],
        "answer_encounter_ids": ids,
        "profiled_encounter_ids": profiled,
        "true_top5_ids": core.true_top_ids(5),
        "description_word_counts": {t: core.word_count(core.description_for(t, spec["lengths"].get(t, "original")))
                                    for t in spec["tool_order"]},
        "prompt_tokens": out["prompt_tokens"],
        "output_tokens": out["output_tokens"],
        "seconds": out["seconds"],
    }
    return record, out["messages"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="quick test: 5 runs into results_smoke/")
    ap.add_argument("--only", choices=["q1", "q2", "q3"], help="run just one experiment")
    ap.add_argument("--max-runs", type=int, help="stop after this many runs")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--results-dir", default=None)
    if argv is None and "ipykernel" in sys.modules:   # called from a notebook: ignore Jupyter's own arguments
        argv = []
    args = ap.parse_args(argv)

    results_dir = Path(args.results_dir) if args.results_dir else core.HERE / ("results_smoke" if args.smoke else "results")
    (results_dir / "transcripts").mkdir(parents=True, exist_ok=True)
    results_file, log_file = results_dir / "runs.jsonl", results_dir / "log.txt"

    plan = build_plan()
    if args.smoke:
        plan = smoke_plan(plan)
    if args.only:
        plan = [r for r in plan if r["experiment"] == args.only]

    done = load_done(results_file)
    todo = [r for r in plan if r["run_id"] not in done]
    if args.max_runs:
        todo = todo[:args.max_runs]

    log(f"Plan: {len(plan)} runs, {len(done & {r['run_id'] for r in plan})} already done, {len(todo)} to do. "
        f"Model {args.model}. Saving to {results_dir}", log_file)
    if not todo:
        log("Nothing left to do.", log_file)
        return

    core.check_ollama(args.host, args.model)
    log(f"Keeping the computer awake: {keep_awake()}", log_file)
    log("Preparing data and models (about a minute) ...", log_file)
    core.setup(verbose=False)
    log(f"True top-5 highest-risk test patients: {core.true_top_ids(5)}", log_file)

    times = []
    timeouts_in_a_row = 0
    for i, spec in enumerate(todo, start=1):
        try:
            record, messages = do_run(spec, args.model, args.host)
            timeouts_in_a_row = 0
        except core.OllamaUnavailable as e:
            timeouts_in_a_row +=1
            record = {**spec, "model": args.model, "status": "timeout", "error": f"Ollama timeout({e})",
                        "finished_at": datetime.now().isoformat(timespec="seconds")}
            messages = []
            if timeouts_in_a_row >= 3:
                appened_line(results_file, record)
                log("STOPPING: 3 runs in a row got no reply.", log_file)  
            return
        except KeyboardInterrupt:
            log("Stopped by you. Run it again to continue where it left off.", log_file)
            return
        except Exception as e:
            # an unexpected bug in one run: save it as an error and keep going
            record = {**spec, "model": args.model, "status": "error", "error": repr(e),
                      "traceback": traceback.format_exc()[-2000:],
                      "finished_at": datetime.now().isoformat(timespec="seconds")}
            messages = []

        (results_dir / "transcripts" / f"{spec['run_id']}.json").write_text(
            json.dumps({"spec": spec, "messages": messages}, default=str, indent=1), encoding="utf-8")
        append_line(results_file, record)

        times.append(record.get("seconds", 0) or 0)
        eta = timedelta(seconds=int(np.mean(times[-20:]) * (len(todo) - i)))
        if record["status"] == "ok":
            log(f"{i}/{len(todo)} {spec['run_id']}: {record['steps']} steps, tools {record['tool_sequence']}, "
                f"{record['seconds']}s  (about {eta} left)", log_file)
        else:
            log(f"{i}/{len(todo)} {spec['run_id']}: ERROR {record['error']}  (saved, moving on)", log_file)

    log(f"All done. Results in {results_file}", log_file)


if __name__ == "__main__":
    main()
