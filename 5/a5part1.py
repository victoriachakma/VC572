import os
import sys
import time
import random
import statistics

# headless pygame: the demo opens a window per frame; here the same renderer draws off-screen
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pygame
from pygame.locals import KEYDOWN, K_ESCAPE

from simple_rl.tasks import GridWorldMDP
from simple_rl.planning.ValueIterationClass import ValueIteration

HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, "media")
os.makedirs(MEDIA, exist_ok=True)

SEED = 0
ARROWS = {"up": "^", "down": "v", "left": "<", "right": ">"}


# helper functions

def generate_MDP(width, height, init_loc, goal_locs, lava_locs, gamma, walls, slip_prob=0.05):
    """Same construction as generate_MDP in value_iteration_update_viz_example.py."""
    return GridWorldMDP(width=width, height=height, init_loc=init_loc, goal_locs=goal_locs,
                        lava_locs=lava_locs, gamma=gamma, walls=walls, slip_prob=slip_prob,
                        lava_cost=1.0, step_cost=0.1)


def run_vi(mdp, delta=0.0001, max_iter=500, seed=SEED):
    """Same calls and timing as the demo: build ValueIteration, run_vi_histories, time both.
    VI estimates the transition table by sampling (1000 samples per state-action), so the
    random seed is fixed to make every run reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    st = time.time()
    vi = ValueIteration(mdp, max_iterations=max_iter, delta=delta)
    num_hist, _, q_act_histories, val_histories = vi.run_vi_histories()
    elapsed = time.time() - st
    return vi, num_hist, q_act_histories, val_histories, elapsed


def render(mdp, policy_hist, value_hist, filename):
    """Draw the final policy/values with simple_rl's own pygame visualizer and save it.
    The visualizer waits for a key press, so we feed it an Escape key and grab the frame."""
    out = os.path.join(MEDIA, filename)
    pygame.init()
    orig_flip, orig_get = pygame.display.flip, pygame.event.get

    def flip():
        orig_flip()
        pygame.image.save(pygame.display.get_surface(), out)

    pygame.display.flip = flip
    pygame.event.get = lambda *a, **k: [pygame.event.Event(KEYDOWN, key=K_ESCAPE)]
    try:
        mdp.visualize_policy_values(lambda s: policy_hist[s], lambda s: value_hist[s])
    finally:
        pygame.display.flip, pygame.event.get = orig_flip, orig_get
    return out


def state_at(vi, x, y):
    for s in vi.get_states():
        if (s.x, s.y) == (x, y):
            return s
    return None


def policy_grid(mdp, vi, q_hist, v_hist):
    rows = []
    for y in range(mdp.height, 0, -1):
        row = []
        for x in range(1, mdp.width + 1):
            if (x, y) in mdp.walls:
                row.append("  #   ")
            elif (x, y) in mdp.goal_locs:
                row.append("  G   ")
            elif (x, y) in mdp.lava_locs:
                row.append("  L   ")
            else:
                s = state_at(vi, x, y)
                row.append(f"{ARROWS.get(q_hist.get(s), '?')}{v_hist[s]:+.2f}")
        rows.append(" ".join(row))
    return "\n".join(rows)


def greedy_path(mdp, vi, q_hist, max_len=50):
    """Follow the policy from the start, ignoring slips, to see which route it takes."""
    moves = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}
    x, y = mdp.init_loc
    path = [(x, y)]
    for _ in range(max_len):
        if (x, y) in mdp.goal_locs or (x, y) in mdp.lava_locs:
            break
        a = q_hist.get(state_at(vi, x, y))
        if a is None:
            break
        dx, dy = moves[a]
        nx, ny = x + dx, y + dy
        if 1 <= nx <= mdp.width and 1 <= ny <= mdp.height and (nx, ny) not in mdp.walls:
            x, y = nx, ny
        path.append((x, y))
        if len(path) > 2 and path[-1] == path[-2]:
            break
    return path


# the problem 1 a-c gridworld: 4x4, goal top-right, lava below it, start bottom-left, wall above start
GRID_ABC = dict(width=4, height=4, init_loc=(1, 1), goal_locs=[(4, 4)], lava_locs=[(4, 3)], walls=[(1, 2)])


# part 1a: the gridworld

def part_a():
    print("\n[1a] 4x4 gridworld (gamma = 0.95, delta = 0.0001, slip = 0.05)")
    mdp = generate_MDP(gamma=0.95, **GRID_ABC)
    vi, n, qh, vh, t = run_vi(mdp)
    render(mdp, qh[-1], vh[-1], "plot_a5_1a_gridworld.png")
    print(f"  converged in {n} iterations, {t:.4f} s")
    print(policy_grid(mdp, vi, qh[-1], vh[-1]))


# part 1b: discount factor

def part_b():
    print("\n[1b] effect of gamma (delta fixed at 0.0001)")
    out = {}
    for g in (0.9, 0.7, 0.1, 0.001, 1.0):
        mdp = generate_MDP(gamma=g, **GRID_ABC)
        vi, n, qh, vh, t = run_vi(mdp)
        render(mdp, qh[-1], vh[-1], f"plot_a5_1b_gamma_{str(g).replace('.', 'p')}.png")
        path = greedy_path(mdp, vi, qh[-1])
        v0 = vh[-1][state_at(vi, 1, 1)]
        out[g] = (n, v0, path)
        print(f"\n  gamma = {g}: {n} iterations, V(start) = {v0:+.4f}, {t:.4f} s")
        print(f"  greedy path from start (ignoring slips): {path}")
        print(policy_grid(mdp, vi, qh[-1], vh[-1]))

    # 1b(ii): a gridworld where gamma = 1 does NOT converge: the start is walled in, so its value
    # keeps dropping by 0.1 (the step cost) every iteration and never settles
    mdp = generate_MDP(width=4, height=4, init_loc=(1, 1), goal_locs=[(4, 4)], lava_locs=[],
                       gamma=1.0, walls=[(1, 2), (2, 1), (2, 2)])
    vi, n, qh, vh, t = run_vi(mdp)
    s0 = state_at(vi, 1, 1)
    print(f"\n  gamma = 1 with the start walled in: {n} iterations (cap is 500), V(start) after the cap = {vh[-1][s0]:+.4f}")
    print(f"    V(start) at iterations 1, 2, 3, 100, 500: " +
          ", ".join(f"{vh[k][s0]:+.2f}" for k in (0, 1, 2, 99, n - 1)))
    out["gamma1_trapped"] = (n, vh[-1][s0])

    # one figure with the five final policies side by side
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.6))
    for ax, g in zip(axes, (0.9, 0.7, 0.1, 0.001, 1.0)):
        img = plt.imread(os.path.join(MEDIA, f"plot_a5_1b_gamma_{str(g).replace('.', 'p')}.png"))
        ax.imshow(img[60:660, 60:660])
        ax.set_title(f"gamma = {g}   ({out[g][0]} iterations)", fontsize=13)
        ax.axis("off")
    fig.suptitle("Problem 1b: final policy and values for each discount factor (delta = 0.0001)", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a5_1b_policies.png"), dpi=100)
    plt.close(fig)
    return out


# part 1c: convergence threshold

def part_c(gamma=0.95):
    print(f"\n[1c] effect of delta (gamma fixed at {gamma})")
    mdp = generate_MDP(gamma=gamma, **GRID_ABC)
    rows = []
    for d in (1, 0.1, 0.01, 0.001, 0.0001):
        vi, n, qh, vh, t = run_vi(mdp, delta=d)
        s0 = state_at(vi, 1, 1)
        # how far is this V(start) from the fully converged answer?
        rows.append((d, n, vh[-1][s0], qh[-1]))
    vi_ref, _, qh_ref, vh_ref, _ = run_vi(mdp, delta=1e-12)
    v_ref = vh_ref[-1][state_at(vi_ref, 1, 1)]
    print(f"  reference V(start) with delta = 1e-12: {v_ref:+.6f}")
    print(f"  {'delta':<8} | {'iterations':<10} | {'V(start)':<10} | {'error vs reference':<18} | same policy as reference?")
    print("  " + "-" * 80)
    res = []
    for d, n, v0, q in rows:
        same = all(q.get(s) == qh_ref[-1].get(s) for s in qh_ref[-1])
        res.append((d, n, v0, abs(v0 - v_ref), same))
        print(f"  {d:<8g} | {n:<10} | {v0:<+10.5f} | {abs(v0 - v_ref):<18.2e} | {same}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ds = [r[0] for r in res]
    ax.semilogx(ds, [r[1] for r in res], "o-", color="steelblue", linewidth=2)
    for d, n, *_ in res:
        ax.annotate(str(n), (d, n), textcoords="offset points", xytext=(0, 8), ha="center")
    ax.invert_xaxis()
    ax.set_xlabel("delta (log scale, smaller to the right)")
    ax.set_ylabel("Iterations until convergence")
    ax.set_title(f"Problem 1c: iterations needed vs. delta (gamma = {gamma})")
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a5_1c_delta.png"), dpi=120)
    plt.close(fig)
    return res, v_ref


# part 1d: walled-in start

def part_d():
    print("\n[1d] start walled in by three walls; all other parameters default")
    # demo defaults, except: 4x4, goal top-right, no lava (the demo's default lava must be removed), 3 walls
    mdp = generate_MDP(width=4, height=4, init_loc=(1, 1), goal_locs=[(4, 4)], lava_locs=[],
                       gamma=0.95, walls=[(1, 2), (2, 1), (2, 2)], slip_prob=0.05)
    vi, n, qh, vh, t = run_vi(mdp)
    render(mdp, qh[-1], vh[-1], "plot_a5_1d_blocked.png")
    s0 = state_at(vi, 1, 1)
    print(f"  converged in {n} iterations; V(start) = {vh[-1][s0]:.6f}")
    print(policy_grid(mdp, vi, qh[-1], vh[-1]))
    unreachable = [(s.x, s.y, vh[-1][s]) for s in vi.get_states()
                   if (s.x, s.y) != (1, 1) and not s.is_terminal()]
    print(f"  values of the {len(unreachable)} non-terminal states the agent can never reach: "
          f"min {min(v for *_, v in unreachable):+.4f}, max {max(v for *_, v in unreachable):+.4f}")
    # transitions out of the start state, as VI estimated them
    print("  transition table at the start state: " +
          "; ".join(f"{a}: " + ", ".join(f"({sp.x},{sp.y}) p={p:.3f}" for sp, p in vi.trans_dict[s0][a].items())
                    for a in vi.actions))

    # the analytic answer: V = -0.1 + 0.95 V  =>  V* = -0.1 / 0.05 = -2,
    # and starting from V_0 = 0, V_k = -2 (1 - 0.95^k)
    ks = np.arange(1, n + 1)
    vs = np.array([vh[k - 1][s0] for k in ks])
    closed = -2 * (1 - 0.95 ** ks)
    print(f"  max |V_k(start) - (-2(1 - 0.95^k))| over all {n} iterations = {np.max(np.abs(vs - closed)):.2e}")
    # the change made by iteration k is |V_k - V_(k-1)| = 0.1 * 0.95^(k-1); VI stops once that is <= delta
    print(f"  final gap to -2: {abs(vs[-1] + 2):.6f};  change at iteration {n}: 0.1 * 0.95^{n - 1} = "
          f"{0.1 * 0.95 ** (n - 1):.3e};  at iteration {n - 1}: {0.1 * 0.95 ** (n - 2):.3e}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, vs, "o", markersize=3, color="steelblue", label="VI value of the start state")
    ax.plot(ks, closed, "-", color="red", linewidth=1.2, label=r"$-2\,(1-0.95^k)$")
    ax.axhline(-2, color="black", linestyle="--", linewidth=1, label="fixed point $V^* = -2$")
    ax.set_xlabel("Iteration $k$")
    ax.set_ylabel("$V_k$(start)")
    ax.set_title("Problem 1d: value of the walled-in start state at each iteration")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a5_1d_convergence.png"), dpi=120)
    plt.close(fig)
    return n, vh[-1][s0], unreachable


# part 1e: grid size vs time

def part_e(sizes=(5, 10, 15, 20, 25), repeats=3):
    print(f"\n[1e] run time vs grid size (demo defaults otherwise; median of {repeats} runs)")
    rows = []
    for w in sizes:
        mdp = generate_MDP(width=w, height=w, init_loc=(1, 1), goal_locs=[(3, 3)], lava_locs=[(3, 2)],
                           gamma=0.95, walls=[(2, 2)])
        totals, builds, loops, iters = [], [], [], []
        for r in range(repeats):
            vi, n, qh, vh, t = run_vi(mdp, seed=SEED + r)
            totals.append(t)
            iters.append(n)
            # same work split in two, to see where the time goes
            random.seed(SEED + r)
            v2 = ValueIteration(mdp, max_iterations=500, delta=0.0001)
            t0 = time.time()
            v2._compute_matrix_from_trans_func()
            t1 = time.time()
            v2.run_vi_histories()
            t2 = time.time()
            builds.append(t1 - t0)
            loops.append(t2 - t1)
        S = len(vi.get_states())
        rows.append((w, S, statistics.median(iters), statistics.median(totals),
                     statistics.median(builds), statistics.median(loops)))
    print(f"  {'grid':<7} | {'|S|':<4} | {'iterations':<10} | {'total time (s)':<14} | {'build P (s)':<11} | {'VI loop (s)':<11} | {'loop / iter / |S| (us)':<10}")
    print("  " + "-" * 92)
    for w, S, n, tot, b, l in rows:
        print(f"  {w}x{w:<5} | {S:<4} | {n:<10g} | {tot:<14.4f} | {b:<11.4f} | {l:<11.4f} | {1e6 * l / n / S:.2f}")
    S = np.array([r[1] for r in rows], float)
    tot = np.array([r[3] for r in rows])
    slope = np.polyfit(np.log(S), np.log(tot), 1)[0]
    print(f"  log-log slope of total time vs |S|: {slope:.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(S, tot, "o-", color="steelblue", linewidth=2, label="Total (as the demo prints it)")
    axes[0].plot(S, [r[4] for r in rows], "s--", color="gray", label="Building the transition table")
    axes[0].plot(S, [r[5] for r in rows], "^--", color="darkorange", label="VI iterations")
    axes[0].set_xlabel("Number of states |S|")
    axes[0].set_ylabel("Time (s)")
    axes[0].set_title("Run time vs. number of states")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9)
    axes[1].plot(S, [r[2] for r in rows], "o-", color="purple", linewidth=2)
    axes[1].set_xlabel("Number of states |S|")
    axes[1].set_ylabel("Iterations until convergence")
    axes[1].set_title("Iterations vs. number of states")
    axes[1].grid(True, alpha=0.3)
    fig.suptitle("Problem 1e: value iteration on larger gridworlds")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a5_1e_scaling.png"), dpi=120)
    plt.close(fig)
    return rows, slope


if __name__ == "__main__":
    print("=" * 70)
    print("SYDE 572 - Assignment 5, Problem 1: Value Iteration")
    print("=" * 70)
    part_a()
    part_b()
    part_c()
    part_d()
    part_e()
    print("\nProblem 1 complete.")
