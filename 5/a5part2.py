import os
import sys
import time
import random
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# simple_rl's experiment runner still calls time.clock(), which was removed in Python 3.8;
# without this line `q_learning_viz_example.py -m agent` crashes on any modern Python
if not hasattr(time, "clock"):
    time.clock = time.perf_counter

from simple_rl.agents import QLearningAgent, RandomAgent
from simple_rl.run_experiments import run_agents_on_mdp, run_single_agent_on_mdp
from simple_rl.tasks import GridWorldMDP

HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, "media")
os.makedirs(MEDIA, exist_ok=True)
SEED = 0

# defaults from q_learning_viz_example.py
DEFAULT_WALLS = [(2, 1), (3, 1), (4, 1), (10, 1), (6, 2), (7, 2), (8, 2), (9, 2), (10, 2), (1, 3), (2, 3),
                 (4, 3), (1, 4), (2, 4), (4, 4), (5, 4), (6, 4), (10, 4), (1, 5), (4, 5), (5, 5), (6, 5),
                 (7, 5), (9, 5), (10, 5), (1, 6), (4, 6), (5, 6), (6, 6), (7, 6), (8, 6), (9, 6), (10, 6),
                 (1, 7), (7, 7), (8, 7), (9, 7), (10, 7), (4, 8), (5, 8), (7, 8), (1, 9), (2, 9), (3, 9),
                 (4, 9), (5, 9), (7, 9), (9, 9), (10, 9), (1, 10), (2, 10), (3, 10), (9, 10), (10, 10)]
DEFAULTS = dict(width=10, height=10, init_loc=(1, 1), goal_locs=[(10, 8)],
                lava_locs=[(9, 1), (8, 5), (2, 5), (8, 3), (1, 8)], gamma=0.95, walls=DEFAULT_WALLS, slip_prob=0.05)
AGENT_DEFAULTS = dict(alpha=0.2, epsilon=0.1, explore="uniform", anneal=False)
# the demo's "-m agent" mode: 60 episodes of at most 200 steps, 5 independent instances
EPISODES, STEPS, INSTANCES = 60, 200, 5


# helper functions

def generate_MDP(width, height, init_loc, goal_locs, lava_locs, gamma, walls, slip_prob):
    """Same construction as generate_MDP in q_learning_viz_example.py."""
    return GridWorldMDP(width=width, height=height, init_loc=init_loc, goal_locs=goal_locs,
                        lava_locs=lava_locs, gamma=gamma, walls=walls, slip_prob=slip_prob,
                        lava_cost=1.0, step_cost=0.1)


def q_agent(mdp, name, **overrides):
    p = dict(AGENT_DEFAULTS, **overrides)
    return QLearningAgent(mdp.get_actions(), name=name, gamma=mdp.gamma, **p)


def run_experiment(agents, mdp, seed=SEED):
    """Run the agents exactly as the demo does (run_agents_on_mdp, 60 episodes x 200 steps,
    5 instances) and read back each agent's per-episode reward, one row per instance."""
    random.seed(seed)
    np.random.seed(seed)
    out_dir = tempfile.mkdtemp(prefix="a5_")
    run_agents_on_mdp(agents, mdp, instances=INSTANCES, episodes=EPISODES, steps=STEPS,
                      open_plot=False, success_reward=1, dir_for_plot=out_dir)
    exp_dir = os.path.join(out_dir, os.listdir(out_dir)[0])
    data = {}
    for a in agents:
        with open(os.path.join(exp_dir, f"{a.name}.csv")) as f:
            rows = [[float(v) for v in line.strip().strip(",").split(",")] for line in f if line.strip()]
        data[a.name] = np.array(rows)              # shape (instances, episodes)
    return data


def summarize(data, label):
    """Final cumulative reward (mean and 95% CI over instances) and the average reward per
    episode over the last 10 episodes (how good the agent is once it has had time to learn)."""
    print(f"\n  {label}")
    print(f"  {'agent':<24} | {'cumulative reward after 60 ep':<32} | {'mean reward, ep 51-60':<22} | {'ep 1-10':<8}")
    print("  " + "-" * 96)
    out = {}
    for name, r in data.items():
        cum = r.sum(axis=1)
        m = cum.mean()
        half = stats.t.ppf(0.975, len(cum) - 1) * cum.std(ddof=1) / np.sqrt(len(cum))
        late, early = r[:, -10:].mean(), r[:, :10].mean()
        out[name] = (m, half, late, early)
        print(f"  {name:<24} | {m:>9.1f} +/- {half:<18.1f} | {late:<22.2f} | {early:.2f}")
    return out


def plot_cumulative(data, title, filename, colors=None):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    eps = np.arange(1, EPISODES + 1)
    palette = ["tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:brown", "tab:pink"]
    k = 0
    for name, r in data.items():
        cum = np.cumsum(r, axis=1)
        m = cum.mean(axis=0)
        half = stats.t.ppf(0.975, cum.shape[0] - 1) * cum.std(axis=0, ddof=1) / np.sqrt(cum.shape[0])
        if name == "Random":
            c, ls = "gray", "--"
        else:
            c, ls = (colors or palette)[k % 6], "-"
            k += 1
        # random is drawn dashed and on top, so it stays visible even where it coincides with another line
        ax.plot(eps, m, ls, color=c, linewidth=2, label=name, zorder=3 if name == "Random" else 2)
        ax.fill_between(eps, m - half, m + half, color=c, alpha=0.15)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Cumulative reward")
    ax.set_title(title + f"\n(mean of {INSTANCES} instances, shaded = 95% CI; {STEPS} steps max per episode)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, filename), dpi=120)
    plt.close(fig)


def run_with_outcomes(agent, mdp, episodes=EPISODES, steps=STEPS):
    """The same episode loop as simple_rl's run_single_agent_on_mdp, but it also records HOW
    each episode ended: 'goal', 'lava' or 'timeout' (200 steps without reaching a terminal state)."""
    out = []
    for _ in range(episodes):
        state, reward, total, ending = mdp.get_init_state(), 0, 0.0, "timeout"
        for step in range(1, steps + 1):
            action = agent.act(state, reward)
            if state.is_terminal():
                break
            reward, next_state = mdp.execute_agent_action(action)
            total += reward
            if next_state.is_terminal():
                ending = "goal" if (next_state.x, next_state.y) in mdp.goal_locs else "lava"
            state = next_state
        mdp.reset()
        agent.end_of_episode()
        out.append((ending, total))
    return out


def outcome_table(mdp, configs, label, last=20, seed=SEED):
    """For each agent configuration, train 5 independent instances and report how the LAST
    `last` episodes ended. (Separate runs from the plotted ones, same settings.)"""
    print(f"\n  how episodes {EPISODES - last + 1}-{EPISODES} ended, {label} (5 instances x {last} episodes = {5 * last}):")
    print(f"  {'agent':<24} | {'goal':<6} | {'lava':<6} | {'timeout':<7} | first episode reaching the goal (per instance)")
    print("  " + "-" * 96)
    res = {}
    for name, make in configs:
        counts = {"goal": 0, "lava": 0, "timeout": 0}
        firsts = []
        for inst in range(INSTANCES):
            random.seed(seed + 1000 + inst)
            np.random.seed(seed + 1000 + inst)
            ag = make()
            eps = run_with_outcomes(ag, mdp)
            for ending, _ in eps[-last:]:
                counts[ending] += 1
            firsts.append(next((i + 1 for i, (e, _) in enumerate(eps) if e == "goal"), None))
        res[name] = (counts, firsts)
        print(f"  {name:<24} | {counts['goal']:<6} | {counts['lava']:<6} | {counts['timeout']:<7} | "
              + ", ".join("never" if f is None else str(f) for f in firsts))
    return res


def optimal_reference(mdp):
    """What a planner that KNOWS the MDP would do: value iteration on the same maze."""
    from simple_rl.planning import ValueIteration
    random.seed(SEED)
    vi = ValueIteration(mdp)
    vi.run_vi()
    s0 = mdp.get_init_state()
    moves = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}
    x, y = mdp.init_loc
    path = [(x, y)]
    states = {(s.x, s.y): s for s in vi.get_states()}
    while (x, y) not in mdp.goal_locs and (x, y) not in mdp.lava_locs and len(path) < 60:
        dx, dy = moves[vi.policy(states[(x, y)])]
        if (x + dx, y + dy) in states:
            x, y = x + dx, y + dy
        path.append((x, y))
    print(f"\n  value iteration on the default maze: V(start) = {vi.value_func[states[mdp.init_loc]]:+.3f}; "
          f"greedy route ({len(path) - 1} moves) ends at {path[-1]} "
          f"({'goal' if path[-1] in mdp.goal_locs else 'lava' if path[-1] in mdp.lava_locs else 'neither'})")
    print(f"  route: {path}")
    return vi.value_func[states[mdp.init_loc]], path


# problem 2b: exploration rate epsilon

def part_b(mdp):
    print("\n[2b] epsilon (alpha = 0.2, uniform exploration, no annealing)")
    agents = [RandomAgent(actions=mdp.get_actions())] + \
             [q_agent(mdp, f"Q-learning eps={e}", epsilon=e) for e in (0.01, 0.5, 0.99)]
    d1 = run_experiment(agents, mdp)
    s1 = summarize(d1, "epsilon in {0.01, 0.5, 0.99}")
    plot_cumulative(d1, "Problem 2b: effect of epsilon", "plot_a5_2b_epsilon.png")

    agents = [RandomAgent(actions=mdp.get_actions())] + \
             [q_agent(mdp, f"Q-learning eps={e}", epsilon=e) for e in (0.0, 0.1, 1.0)]
    d2 = run_experiment(agents, mdp)
    s2 = summarize(d2, "epsilon in {0, 0.1 (default), 1}")
    plot_cumulative(d2, "Problem 2b(i, ii): epsilon = 0 and epsilon = 1", "plot_a5_2b_epsilon_0_1.png",
                    colors=["tab:red", "tab:blue", "tab:olive"])
    o = outcome_table(mdp, [("Random", lambda: RandomAgent(actions=mdp.get_actions()))] +
                      [(f"Q-learning eps={e}", (lambda e=e: q_agent(mdp, f"eps={e}", epsilon=e)))
                       for e in (0.0, 0.01, 0.1, 0.5, 0.99, 1.0)], "by epsilon")

    # epsilon = 1 acts completely at random, but Q-learning is off-policy: is it still learning?
    # Train with epsilon = 1 for 60 episodes, then switch to greedy (epsilon = 0, still learning)
    # for 10 episodes, and compare with a brand-new greedy agent over its first 10 episodes.
    print("\n  off-policy check: goals reached in 10 greedy episodes (epsilon = 0), 10 runs each:")
    res = {}
    for label, pre in (("fresh agent, no training", None), ("after 60 episodes at epsilon = 1", 1.0)):
        goals = []
        for seed in range(10):
            random.seed(200 + seed)
            np.random.seed(200 + seed)
            ag = q_agent(mdp, "probe", epsilon=pre if pre is not None else 0.0)
            if pre is not None:
                run_with_outcomes(ag, mdp, episodes=EPISODES)
            ag.epsilon = 0.0
            goals.append(sum(e == "goal" for e, _ in run_with_outcomes(ag, mdp, episodes=10)))
        res[label] = goals
        print(f"    {label:<34}: {sum(goals)}/100  (per run: {goals})")
    return s1, s2, res


# problem 2c: learning rate alpha

def part_c(mdp):
    print("\n[2c] alpha (epsilon = 0.1, uniform exploration, no annealing)")
    agents = [RandomAgent(actions=mdp.get_actions())] + \
             [q_agent(mdp, f"Q-learning alpha={a}", alpha=a) for a in (0.01, 0.5, 0.99)]
    d = run_experiment(agents, mdp)
    s = summarize(d, "alpha in {0.01, 0.5, 0.99}")
    plot_cumulative(d, "Problem 2c: effect of the learning rate alpha", "plot_a5_2c_alpha.png")
    outcome_table(mdp, [(f"Q-learning alpha={a}", (lambda a=a: q_agent(mdp, f"alpha={a}", alpha=a)))
                        for a in (0.01, 0.2, 0.5, 0.99)], "by alpha")
    return s


# problem 2d: exploration scheme

def part_d(mdp):
    print("\n[2d] uniform (epsilon-greedy) vs softmax exploration (other parameters default)")
    agents = [RandomAgent(actions=mdp.get_actions()),
              q_agent(mdp, "Q-learning uniform", explore="uniform"),
              q_agent(mdp, "Q-learning", explore="softmax")]   # the library names it "Q-learning-softmax"
    d = run_experiment(agents, mdp)
    s = summarize(d, "uniform vs softmax")
    plot_cumulative(d, "Problem 2d: uniform (epsilon-greedy) vs. softmax exploration", "plot_a5_2d_explore.png")
    outcome_table(mdp, [("Q-learning uniform", lambda: q_agent(mdp, "u", explore="uniform")),
                        ("Q-learning softmax", lambda: q_agent(mdp, "s", explore="softmax"))], "by exploration scheme")

    # how random is softmax with beta = 0.2? probabilities for a few typical Q-value gaps
    ag = q_agent(mdp, "probe", explore="softmax")
    s0 = mdp.get_init_state()
    print("  softmax action probabilities (beta = 0.2) when one action's Q is higher by:")
    for gap in (0.0, 0.1, 0.3, 0.5, 1.0):
        for a in ag.actions:
            ag.q_func[s0][a] = 0.0
        ag.q_func[s0][ag.actions[0]] = gap
        p = ag.get_action_distr(s0)
        print(f"    {gap:<4}: best action {p[0]:.3f}, each other action {p[1]:.3f}")
    return s


# problem 2e: annealing

def part_e(mdp):
    print("\n[2e] annealing on vs off (other parameters default)")
    agents = [RandomAgent(actions=mdp.get_actions()),
              q_agent(mdp, "Q-learning no anneal", anneal=False),
              q_agent(mdp, "Q-learning anneal", anneal=True)]
    d = run_experiment(agents, mdp)
    s = summarize(d, "anneal off vs on")
    plot_cumulative(d, "Problem 2e: annealing", "plot_a5_2e_anneal.png")
    outcome_table(mdp, [("Q-learning no anneal", lambda: q_agent(mdp, "n", anneal=False)),
                        ("Q-learning anneal", lambda: q_agent(mdp, "a", anneal=True))], "annealing")
    # how much do alpha and epsilon actually shrink over one 60-episode run?
    random.seed(SEED)
    np.random.seed(SEED)
    ag = q_agent(mdp, "anneal probe", anneal=True)
    run_single_agent_on_mdp(ag, mdp, episodes=EPISODES, steps=STEPS)
    print(f"  after one run: {ag.step_number} steps, {ag.episode_number} episodes -> "
          f"alpha {ag.alpha_init} -> {ag.alpha:.4f}, epsilon {ag.epsilon_init} -> {ag.epsilon:.4f} "
          f"(factor {ag.alpha_init / ag.alpha:.3f})")
    for n_ep, n_steps in ((500, 200), (2000, 200)):
        f = 1 + (n_ep * n_steps / 1000) * (n_ep + 1) / 2000
        print(f"  if it ran {n_ep} full-length episodes: divide by {f:.1f} -> epsilon {0.1 / f:.4f}")
    return s, (ag.step_number, ag.alpha, ag.epsilon)


# problem 2f: walled-in start

def part_f():
    print("\n[2f] start walled in (default maze plus walls at (1,2) and (2,2); (2,1) is already a wall)")
    p = dict(DEFAULTS)
    p["walls"] = DEFAULT_WALLS + [(1, 2), (2, 2)]
    mdp = generate_MDP(**p)
    agents = [RandomAgent(actions=mdp.get_actions()), q_agent(mdp, "Q-learning")]
    d = run_experiment(agents, mdp)
    s = summarize(d, "walled-in start")
    plot_cumulative(d, "Problem 2f: start surrounded by walls", "plot_a5_2f_blocked.png")
    for name, r in d.items():
        print(f"  {name}: every episode's reward = {np.unique(np.round(r, 6))}")
    # what the Q-table looks like after training
    random.seed(SEED)
    np.random.seed(SEED)
    ag = q_agent(mdp, "probe")
    run_single_agent_on_mdp(ag, mdp, episodes=EPISODES, steps=STEPS)
    s0 = mdp.get_init_state()
    qv = {a: ag.q_func[s0][a] for a in ag.actions}
    print(f"  Q-values at the start after training: " + ", ".join(f"{a} {v:+.3f}" for a, v in qv.items()))
    print(f"  states with any Q entry: {len(ag.q_func)}  (fixed point of Q = -0.1 + 0.95 Q is -2)")
    return s, qv


if __name__ == "__main__":
    print("=" * 70)
    print("SYDE 572 - Assignment 5, Problem 2: Q-learning")
    print("=" * 70)
    mdp = generate_MDP(**DEFAULTS)
    optimal_reference(mdp)
    part_b(mdp)
    part_c(mdp)
    part_d(mdp)
    part_e(mdp)
    part_f()
    print("\nProblem 2 complete.")
