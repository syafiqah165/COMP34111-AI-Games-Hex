
import csv
import re
import statistics
import subprocess
import sys
import time
import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import comb


NUM_GAMES = 10
START_SEED = 1234
BOARD_SIZE = 11                 # coursework default
GAME_TIMEOUT = 600              # seconds before a game counts as a timeout
RESULTS_FILE = "results.csv"
ALPHA = 0.05  # significance level for decision line


OUR_NAME = "Group016Agent"
OPP_NAME = "NaiveAgent"

OUR_AGENT = "agents.Group016.Group016Agent Group016Agent"
OPP_AGENT = "agents.DefaultAgents.NaiveAgent NaiveAgent"

# Matches lines such as "  Red: 19.025 s" / "  Blue: 0.016 s"
MOVE_TIME_RE = re.compile(r"^\s*(Red|Blue):\s*(\d+(?:\.\d+)?)\s*s\b",
                          re.IGNORECASE | re.MULTILINE)
MOVE_COUNT_RE = re.compile(r"^\s*(Red|Blue)\D{0,20}?(\d+)\s+moves?\b",
                           re.IGNORECASE | re.MULTILINE)


# this is to identify the winner
def parse_winner_colour(output):
    """Find the line starting with 'winner,' and return its 2nd value (Red/Blue)."""
    for line in output.splitlines():
        if line.strip().lower().startswith("winner,"):
            parts = line.strip().split(",")
            if len(parts) >= 2:
                return parts[1].strip().capitalize()
    return ""

# extracts both players' move times


def parse_move_times(output):
    """Return {'Red': seconds, 'Blue': seconds}, using the last match for each colour."""
    times = {}
    for colour, value in MOVE_TIME_RE.findall(output):
        times[colour.capitalize()] = float(value)
    return times

# extracts both player's move counts (if engine prints them)


def parse_move_counts(output):
    counts = {}
    for colour, value in MOVE_COUNT_RE.findall(output):
        counts[colour.capitalize()] = int(value)
    return counts

# runs one game


def run_game(job, board_size, timeout):
    our_colour = job["our_colour"]
    opp_colour = "Blue" if our_colour == "Red" else "Red"
    cmd = [
        sys.executable, "Hex.py",
        "-p1", job["red_agent"],
        "-p2", job["blue_agent"],
        "-b", str(board_size),
        "--seed", str(job["seed"]),
    ]

    result = {
        "game": job["game"], "pair": job["pair"], "seed": job["seed"],
        "red": job["red_name"], "blue": job["blue_name"],
        "our_colour": our_colour, "winner_colour": "", "winner": "",
        "duration": 0.0, "our_move_time": None, "opp_move_time": None,
        "our_moves": None, "opp_moves": None, "status": "ok",
    }

    start = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout)
        result["duration"] = time.perf_counter() - start
        output = proc.stdout + "\n" + proc.stderr

        if proc.returncode != 0 or "Traceback" in output:
            result["status"] = "crash"

        # winner: translate colour -> agent
        colour = parse_winner_colour(output)
        result["winner_colour"] = colour
        if colour:
            result["winner"] = (job["our_name"] if colour == our_colour
                                else job["opp_name"])
        elif result["status"] == "ok":
            result["status"] = "no_result"

        # move times: pick ours/theirs based on colour assignment
        times = parse_move_times(output)
        counts = parse_move_counts(output)
        opp_colour = "Blue" if our_colour == "Red" else "Red"
        result["our_move_time"] = times.get(our_colour)
        result["opp_move_time"] = times.get(opp_colour)
        result["our_moves"] = counts.get(our_colour)
        result["opp_moves"] = counts.get(opp_colour)

    except subprocess.TimeoutExpired:
        result["duration"] = time.perf_counter() - start
        result["status"] = "timeout"

    return result

# builds paired-seed schedul: each seed is played twice, colours swapped


def build_schedule(num_games, start_seed, args):
    pairs = (num_games + 1) // 2
    jobs = []
    for p in range(pairs):
        seed = start_seed + p
        for swap in (False, True):
            ours_red = not swap
            jobs.append({
                "game": len(jobs) + 1, "pair": p + 1, "seed": seed,
                "our_colour": "Red" if ours_red else "Blue",
                "red_agent": args.ours if ours_red else args.opp,
                "blue_agent": args.opp if ours_red else args.ours,
                "red_name": args.our_name if ours_red else args.opp_name,
                "blue_name": args.opp_name if ours_red else args.our_name,
                "our_name": args.our_name, "opp_name": args.opp_name,
            })
    return jobs

# runs multiple games. optionally severaal at once


def run_matches(args):
    jobs = build_schedule(args.games, args.seed, args)
    total = len(jobs)
    if total != args.games:
        print(f"Note: {args.games} is odd, so playing {total} games "
              f"(every seed is played twice with colours swapped).")
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_game, j, args.board, args.timeout): j
                   for j in jobs}
        for done, fut in enumerate(as_completed(futures), start=1):
            res = fut.result()
            results.append(res)
            print(f"[{done}/{total}] Game {res['game']} (pair {res['pair']}, "
                  f"seed {res['seed']}): Red={res['red']} Blue={res['blue']} "
                  f"-> {res['status']} | winner={res['winner'] or '-'} "
                  f"| {res['duration']:.1f}s")
    return sorted(results, key=lambda r: r["game"])

# statistics helpers


def _mean(values):
    return statistics.mean(values) if values else None


def _fmt(value, unit="s", digits=3):
    return f"{value:.{digits}f}{unit}" if value is not None else "n/a"


def binom_upper(k, n):
    """P(X >= k) for X ~ Binomial(n, 0.5): chance of k+ wins if bots are equal."""
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n


def binom_lower(k, n):
    """P(X <= k) for X ~ Binomial(n, 0.5)."""
    return sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n


def per_move(rows, colour=None):
    """Pooled mean time per move: total move time / total moves."""
    use = [r for r in rows
           if r["our_move_time"] is not None and r["our_moves"]
           and (colour is None or r["our_colour"] == colour)]
    moves = sum(r["our_moves"] for r in use)
    return (sum(r["our_move_time"] for r in use) / moves) if moves else None


# generate report :
def generate_report(results, args):
    our_name, opp_name = args.our_name, args.opp_name
    completed = [r for r in results if r["status"] == "ok"]
    crashes = sum(r["status"] == "crash" for r in results)
    timeouts = sum(r["status"] == "timeout" for r in results)
    no_result = sum(r["status"] == "no_result" for r in results)

    ours = sum(r["winner"] == our_name for r in completed)
    theirs = sum(r["winner"] == opp_name for r in completed)
    n = ours + theirs
    win_rate = (ours / n * 100) if n else 0.0
    avg_duration = _mean([r["duration"] for r in completed])

    def our_times(colour=None):
        return [r["our_move_time"] for r in results
                if r["our_move_time"] is not None
                and (colour is None or r["our_colour"] == colour)]

    # pair breakdown: only pairs when both games completed
    by_pair = {}
    for r in completed:
        by_pair.setdefault(r["pair"], []).append(r["winner"] == our_name)
    full_pairs = [w for w in by_pair.values() if len(w) == 2]
    won_both = sum(sum(w) == 2 for w in full_pairs)
    split = sum(sum(w) == 1 for w in full_pairs)
    lost_both = sum(sum(w) == 0 for w in full_pairs)

    # Save CSV
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["game", "pair", "seed", "red", "blue", "our_colour",
                         "winner_colour", "winner", "status", "duration_s",
                         "our_move_time_s", "opp_move_time_s",
                         "our_moves", "opp_moves", "our_s_per_move"])
        for r in results:
            spm = (r["our_move_time"] / r["our_moves"]
                   if r["our_move_time"] is not None and r["our_moves"] else "")
            writer.writerow([
                r["game"], r["pair"], r["seed"], r["red"], r["blue"],
                r["our_colour"], r["winner_colour"], r["winner"], r["status"],
                f"{r['duration']:.2f}",
                "" if r["our_move_time"] is None else r["our_move_time"],
                "" if r["opp_move_time"] is None else r["opp_move_time"],
                "" if r["our_moves"] is None else r["our_moves"],
                "" if r["opp_moves"] is None else r["opp_moves"],
                spm,
            ])

    print(f"PERFORMANCE REPORT: {our_name} vs {opp_name}")
    print("=" * 52)
    print(f"Total games run:          {len(results)}")
    print(f"Games completed:          {len(completed)}")
    print(f"{our_name} wins:      {ours}")
    print(f"{opp_name} wins:        {theirs}")
    print(f"{our_name} win rate:  {win_rate:.1f}%")
    print(f"Avg game duration:        {_fmt(avg_duration, digits=2)}")

    print("\nPaired seeds (same seed, colours swapped):")
    print(f"  pairs completed: {len(full_pairs)} | won both: {won_both} "
          f"| split: {split} | lost both: {lost_both}")

    print("\nGroup016 total move time per game (start-up excluded):")
    print(f"  as Red:                 {_fmt(_mean(our_times('Red')))}")
    print(f"  as Blue:                {_fmt(_mean(our_times('Blue')))}")
    print(f"  overall:                {_fmt(_mean(our_times()))}")
    print("Group016 mean time per move (total time / total moves):")
    print(
        f"  as Red:                 {_fmt(per_move(results, 'Red'), digits=4)}")
    print(
        f"  as Blue:                {_fmt(per_move(results, 'Blue'), digits=4)}")
    print(f"  overall:                {_fmt(per_move(results), digits=4)}")
    if per_move(results) is None and completed:
        print("  (no move counts parsed: adjust MOVE_COUNT_RE for your Hex.py output)")
    if args.workers > 1:
        print(
            f"  (ran {args.workers} games at once: timings are inflated by shared CPU load)")

    print("\nSignificance (exact one-sided binomial test, H0: equal strength):")
    if n:
        p_up = binom_upper(ours, n)
        p_low = binom_lower(ours, n)
        print(f"  P(>= {ours} wins in {n} games if equal) = {p_up:.4f}")
        if p_up < ALPHA:
            decision = f"{our_name} is significantly BETTER (p < {ALPHA})"
        elif p_low < ALPHA:
            decision = f"{our_name} is significantly WORSE (p < {ALPHA})"
        else:
            decision = f"INCONCLUSIVE at alpha = {ALPHA}: play more games"
        print(f"  Decision: {decision}")
    else:
        print("  n/a (no completed games)")

    print(
        f"\nCrashes: {crashes} | Timeouts: {timeouts} | Unparsed results: {no_result}")
    print(f"Per-game results saved to {args.out}")


def parse_args():
    ap = argparse.ArgumentParser(
        description="Run Hex matches and summarise results.")
    ap.add_argument("--ours", default=OUR_AGENT,
                    help="our agent command string")
    ap.add_argument("--opp", default=OPP_AGENT,
                    help="opponent agent command string")
    ap.add_argument("--our-name", default=OUR_NAME,
                    help="display name of our agent")
    ap.add_argument("--opp-name", default=OPP_NAME,
                    help="display name of the opponent")
    ap.add_argument("--games", type=int, default=NUM_GAMES,
                    help="total games (rounded up to an even number)")
    ap.add_argument("--seed", type=int, default=START_SEED,
                    help="starting seed")
    ap.add_argument("--board", type=int, default=BOARD_SIZE, help="board size")
    ap.add_argument("--timeout", type=int, default=GAME_TIMEOUT,
                    help="seconds before a game counts as a timeout")
    ap.add_argument("--workers", type=int, default=1,
                    help="games to run at once (needs spare CPU cores)")
    ap.add_argument("--out", default=RESULTS_FILE, help="CSV output file")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow overwriting an existing output file")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if os.path.exists(args.out) and not args.overwrite:
        sys.exit(
            f"{args.out} already exists. Choose another --out or pass --overwrite.")
    generate_report(run_matches(args), args)
