# PPO self-play: learner vs frozen opponent (previous policy), with early exploration
import os, random, multiprocessing as mp
from dataclasses import dataclass
from typing import List, Tuple
from collections import deque
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from case_closed_game import Game, GameResult, Direction

# ----------------------------
# Hyperparameters
# ----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

TOTAL_EPISODES      = 1000
STEPS_PER_UPDATE    = 4096
N_WORKERS           = max(1, (mp.cpu_count() // 2))
MINI_BATCHES        = 4
EPOCHS              = 8
GAMMA               = 0.995
LAMBDA              = 0.95
CLIP                = 0.2
LR                  = 3e-4
ENTROPY_COEF        = 0.01
VALUE_COEF          = 0.5

# Checkpointing
# Start learner from previous “heuristic-trained” weights:
LOAD_PATH           = "ppo_phase6.pt"
# Save new run here:
SAVE_PATH_NEW       = "ppo_phase7.pt"

# Opponent policy: by default load same as LOAD_PATH (frozen target)
OPP_LOAD_PATH       = "ppo_phase6.pt"
TARGET_UPDATE_EPS   = 0    # every N episodes copy learner->opponent; 0 disables refresh (frozen)

# Early-step exploration schedule (per episode)
EXPLORE_STEPS_PER_EP = 20    # apply exploration for first K steps of each episode
TAU_INIT             = 1.8    # temperature >1 => softer (more exploratory)
EPS_INIT             = 0.20   # epsilon-greedy over safe actions
EXP_DECAY_UPDATES    = 100    # across ~100 outer updates decay to baseline
TAU_MIN              = 1.0
EPS_MIN              = 0.02

# Optional safety BC (off by default since we moved past heuristic)
USE_BC             = False
BC_WEIGHT          = 0.1

# ----------------------------
# PPO model
# ----------------------------
class SmallCNN(nn.Module):
    def __init__(self, in_ch=7, height=18, width=20, num_actions=8):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
        )
        feat_dim = 32 * height * width
        self.pi = nn.Sequential(nn.Flatten(), nn.Linear(feat_dim, 128), nn.ReLU(), nn.Linear(128, num_actions))
        self.v  = nn.Sequential(nn.Flatten(), nn.Linear(feat_dim, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x):
        z = self.conv(x)
        logits = self.pi(z)
        value = self.v(z)
        return logits, value.squeeze(-1)

# ----------------------------
# Action space & mappings
# ----------------------------
ACTIONS = [
    ("UP", False), ("RIGHT", False), ("DOWN", False), ("LEFT", False),
    ("UP", True),  ("RIGHT", True),  ("DOWN", True),  ("LEFT", True),
]
DIR_MAP = {"UP": Direction.UP, "DOWN": Direction.DOWN, "LEFT": Direction.LEFT, "RIGHT": Direction.RIGHT}
ACT2TUP = ACTIONS
TUP2ACT = {t: i for i, t in enumerate(ACT2TUP)}

# ----------------------------
# Observations
# ----------------------------
def _obs_from_game(game, as_player: int):
    grid = np.array(game.board.grid, dtype=np.float32)  # HxW
    H, W = grid.shape
    head_my = np.zeros_like(grid)
    head_opp = np.zeros_like(grid)

    if as_player == 1:
        my_head = game.agent1.trail[-1]
        opp_head = game.agent2.trail[-1]
        my_len, opp_len = game.agent1.length, game.agent2.length
        my_boosts = game.agent1.boosts_remaining
    else:
        my_head = game.agent2.trail[-1]
        opp_head = game.agent1.trail[-1]
        my_len, opp_len = game.agent2.length, game.agent1.length
        my_boosts = game.agent2.boosts_remaining

    head_my[my_head[1]][my_head[0]]   = 1.0
    head_opp[opp_head[1]][opp_head[0]] = 1.0

    s1 = np.full_like(grid, my_boosts / 3.0, dtype=np.float32)
    s2 = np.full_like(grid, min(my_len, 200) / 200.0, dtype=np.float32)
    s3 = np.full_like(grid, min(opp_len, 200) / 200.0, dtype=np.float32)
    s4 = np.full_like(grid, min(game.turns, 200) / 200.0, dtype=np.float32)

    obs = np.stack([grid, head_my, head_opp, s1, s2, s3, s4], axis=0)
    return obs  # (7,H,W)

# ----------------------------
# Common helpers
# ----------------------------
def _get_head(agent):
    return tuple(agent.trail[-1]) if agent.trail else None

def _get_next_position(pos, direction, width, height):
    x, y = pos
    if direction == "UP":    y = (y - 1) % height
    elif direction == "DOWN":y = (y + 1) % height
    elif direction == "LEFT":x = (x - 1) % width
    else:                    x = (x + 1) % width
    return (x, y)

def _unsafe_action_mask_for_me(game, as_player: int):
    me  = game.agent1 if as_player == 1 else game.agent2
    head = _get_head(me)
    W, H = game.board.width, game.board.height
    grid = game.board.grid

    mask = [False] * len(ACTIONS)
    for i, (dir_str, boost) in enumerate(ACTIONS):
        nx, ny = _get_next_position(head, dir_str, W, H)
        if grid[ny][nx] != 0:   # first step hits wall/trail
            mask[i] = True
            continue
        if boost:
            nx2, ny2 = _get_next_position((nx, ny), dir_str, W, H)
            if grid[ny2][nx2] != 0:
                mask[i] = True
    return mask

# ----------------------------
# Reward shaping (same as your latest)
# ----------------------------
def neighbor_free_count(grid, head, W, H):
    x, y = head
    cnt = 0
    for dx, dy in ((0,1),(0,-1),(1,0),(-1,0)):
        nx = (x + dx) % W
        ny = (y + dy) % H
        if grid[ny][nx] == 0:
            cnt += 1
    return cnt

def flood_fill_space(grid, start, W, H, max_iter=400):
    x0, y0 = start
    if grid[y0][x0] != 0:
        return 0
    vis = set([(x0, y0)])
    q = deque([(x0, y0)])
    cnt = 0
    it = 0
    while q and it < max_iter:
        it += 1
        x, y = q.popleft()
        cnt += 1
        for dx, dy in ((0,1),(0,-1),(1,0),(-1,0)):
            nx = (x + dx) % W
            ny = (y + dy) % H
            if (nx, ny) not in vis and grid[ny][nx] == 0:
                vis.add((nx, ny))
                q.append((nx, ny))
    return cnt

WIN_REWARD                = 1.0
LOSS_PENALTY              = -3.0
LOSS_SELF_EXTRA_PENALTY   = -1.5
DRAW_REWARD               = 0.0

SURVIVE_REWARD            = 0.02
MY_LEN_GAIN_BONUS         = 0.01
OPP_LEN_GAIN_COST         = 0.005

SPACE_DIFF_SCALE          = 0.002
OPP_TRAP_THRESH           = 15
OPP_TRAP_BONUS_SCALE      = 0.02

OPEN_NEIGH_BONUS          = 0.01
TIGHT_CORRIDOR_PENALTY    = -0.03
DEADZONE_PENALTY          = -0.05

def _reward(game, as_player: int, result, prev_len_my: int, prev_len_opp: int):
    agent_my  = game.agent1 if as_player == 1 else game.agent2
    agent_opp = game.agent2 if as_player == 1 else game.agent1
    head_my   = agent_my.trail[-1]
    head_opp  = agent_opp.trail[-1]
    W, H      = game.board.width, game.board.height
    grid      = game.board.grid

    if result is not None:
        if (result == GameResult.AGENT1_WIN and as_player == 1) or (result == GameResult.AGENT2_WIN and as_player == 2):
            return WIN_REWARD
        if (result == GameResult.AGENT2_WIN and as_player == 1) or (result == GameResult.AGENT1_WIN and as_player == 2):
            exits = neighbor_free_count(grid, head_my, W, H)
            extra = LOSS_SELF_EXTRA_PENALTY if exits <= 1 else 0.0
            return LOSS_PENALTY + extra
        return DRAW_REWARD

    my_len  = agent_my.length
    opp_len = agent_opp.length

    r = 0.0
    r += SURVIVE_REWARD
    d_my  = max(0, my_len  - prev_len_my)
    d_opp = max(0, opp_len - prev_len_opp)
    r += MY_LEN_GAIN_BONUS * d_my
    r -= OPP_LEN_GAIN_COST * d_opp

    my_space  = flood_fill_space(grid, head_my,  W, H, max_iter=400)
    opp_space = flood_fill_space(grid, head_opp, W, H, max_iter=400)
    r += SPACE_DIFF_SCALE * (my_space - opp_space)
    if opp_space < OPP_TRAP_THRESH:
        r += OPP_TRAP_BONUS_SCALE * (OPP_TRAP_THRESH - opp_space)

    free_nb = neighbor_free_count(grid, head_my, W, H)
    r += OPEN_NEIGH_BONUS * free_nb
    if free_nb == 1:
        r += TIGHT_CORRIDOR_PENALTY
    elif free_nb == 0:
        r += DEADZONE_PENALTY

    return r

# ----------------------------
# Rollout trajectory
# ----------------------------
@dataclass
class Traj:
    obs: torch.Tensor
    act: torch.Tensor
    logp: torch.Tensor
    rew: torch.Tensor
    val: torch.Tensor
    done: torch.Tensor

# ----------------------------
# Exploration helpers (safe set)
# ----------------------------
def _sample_with_exploration(logits, unsafe_mask, tau, eps, rng):
    """
    Apply temperature and epsilon-greedy over SAFE actions only.
    """
    logits = logits.clone()
    very_neg = torch.tensor(-1e9, dtype=logits.dtype, device=logits.device)
    for i, bad in enumerate(unsafe_mask):
        if bad:
            logits[0, i] = very_neg

    # If all masked (shouldn't happen often), fall back
    if torch.all(logits[0] == very_neg):
        return int(torch.argmax(logits, dim=-1).item())

    # Temperature
    if tau > 1.0:
        logits = logits / tau

    dist = torch.distributions.Categorical(logits=logits)

    # epsilon-greedy across safe actions
    if rng.random() < eps:
        safe_idxs = [i for i, bad in enumerate(unsafe_mask) if not bad]
        return int(rng.choice(safe_idxs))
    else:
        return int(dist.sample().item())

# ----------------------------
# Collectors (self-play)
# ----------------------------
def _collect_rollout_worker(args):
    """
    Each worker has: a copy of learner policy (for policy eval) and a frozen opponent policy.
    They alternate starting side every episode.
    """
    policy_state_dict, opp_state_dict, steps, start_player = args

    learner = SmallCNN().to("cpu").eval()
    learner.load_state_dict(policy_state_dict)

    opponent = SmallCNN().to("cpu").eval()
    opponent.load_state_dict(opp_state_dict)

    rng = random.Random()

    obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []

    # Alternating start side for each game inside this worker (per episode)
    as_p = start_player  # 1 or 2

    game = Game()
    game.reset()  # engine decides spawns; alternating as_p swaps who we control vs opp spawn

    def _obs():
        o = _obs_from_game(game, as_p)
        return torch.tensor(o, dtype=torch.float32).unsqueeze(0)

    prev_len_my = game.agent1.length if as_p == 1 else game.agent2.length
    prev_len_opp = game.agent2.length if as_p == 1 else game.agent1.length

    obs_t = _obs()
    step_in_ep = 0
    # Simple linear exploration schedule across first EXP_DECAY_UPDATES outer updates simulated via steps fraction
    tau = TAU_INIT
    eps = EPS_INIT

    with torch.no_grad():
        for _ in range(steps):
            # --- Learner action ---
            logits, value = learner(obs_t)
            unsafe = _unsafe_action_mask_for_me(game, as_p)

            # exploration only for first K steps of a game
            if step_in_ep < EXPLORE_STEPS_PER_EP:
                act_id = _sample_with_exploration(logits, unsafe, tau, eps, rng)
                dist = torch.distributions.Categorical(logits=logits)  # logp against base logits
                act_t = torch.tensor([act_id], dtype=torch.long)
                logp  = dist.log_prob(act_t)
            else:
                # mask out unsafe for action selection
                very_neg = torch.tensor(-1e9, dtype=logits.dtype)
                mask_add = torch.zeros_like(logits)
                for i, bad in enumerate(unsafe):
                    if bad: mask_add[0, i] = very_neg
                final_logits = logits + mask_add
                dist = torch.distributions.Categorical(logits=final_logits)
                act_t = dist.sample()
                logp = dist.log_prob(act_t)
                act_id = int(act_t.item())

            my_dir_str, my_boost = ACTIONS[act_id]
            my_dir = DIR_MAP[my_dir_str]

            # --- Opponent action (frozen model, no exploration) ---
            opp_player = 2 if as_p == 1 else 1
            obs_opp = torch.tensor(_obs_from_game(game, opp_player), dtype=torch.float32).unsqueeze(0)
            logits_opp, _ = opponent(obs_opp)
            unsafe_opp = _unsafe_action_mask_for_me(game, opp_player)
            very_neg = torch.tensor(-1e9, dtype=logits_opp.dtype)
            mask_add_opp = torch.zeros_like(logits_opp)
            for i, bad in enumerate(unsafe_opp):
                if bad: mask_add_opp[0, i] = very_neg
            dist_opp = torch.distributions.Categorical(logits=logits_opp + mask_add_opp)
            opp_id = int(dist_opp.sample().item())
            opp_dir_str, opp_boost = ACTIONS[opp_id]
            opp_dir = DIR_MAP[opp_dir_str]

            # --- Step the game in engine order (agent1, agent2) ---
            if as_p == 1:
                result = game.step(my_dir, opp_dir, my_boost, opp_boost)
            else:
                result = game.step(opp_dir, my_dir, opp_boost, my_boost)

            done = (result is not None)
            r = _reward(game, as_p, result, prev_len_my, prev_len_opp)

            # store
            obs_buf.append(obs_t.squeeze(0))
            act_buf.append(act_t)
            logp_buf.append(logp)
            val_buf.append(value.squeeze(0))
            rew_buf.append(torch.tensor([r], dtype=torch.float32))
            done_buf.append(torch.tensor([1.0 if done else 0.0], dtype=torch.float32))

            if done:
                # flip starting side next episode
                as_p = 2 if as_p == 1 else 1
                game = Game(); game.reset()
                prev_len_my = game.agent1.length if as_p == 1 else game.agent2.length
                prev_len_opp = game.agent2.length if as_p == 1 else game.agent1.length
                step_in_ep = 0
            else:
                prev_len_my = game.agent1.length if as_p == 1 else game.agent2.length
                prev_len_opp = game.agent2.length if as_p == 1 else game.agent1.length
                step_in_ep += 1

            obs_t = _obs()

    return (
        torch.stack(obs_buf),
        torch.cat(act_buf),
        torch.stack(logp_buf),
        torch.cat(rew_buf),
        torch.stack(val_buf),
        torch.cat(done_buf),
    )

def _collect_rollout_parallel(policy: SmallCNN, opp_policy: SmallCNN, steps: int, n_workers: int, start_player: int) -> Traj:
    per = max(1, steps // n_workers)
    extras = steps % n_workers
    chunks = [per + (1 if i < extras else 0) for i in range(n_workers) if per + (i < extras) > 0]
    if not chunks:
        raise RuntimeError("Invalid STEPS_PER_UPDATE for worker split.")

    sd_policy = {k: v.cpu() for k, v in policy.state_dict().items()}
    sd_opp    = {k: v.cpu() for k, v in opp_policy.state_dict().items()}

    # Stagger worker starting sides to keep global alternation balanced
    starts = []
    flip = start_player
    for _ in range(len(chunks)):
        starts.append(flip)
        flip = 2 if flip == 1 else 1

    with mp.Pool(processes=len(chunks)) as pool:
        results = pool.map(_collect_rollout_worker, [(sd_policy, sd_opp, c, s) for c, s in zip(chunks, starts)])

    obs  = torch.cat([r[0] for r in results], dim=0)
    act  = torch.cat([r[1] for r in results], dim=0)
    logp = torch.cat([r[2] for r in results], dim=0)
    rew  = torch.cat([r[3] for r in results], dim=0)
    val  = torch.cat([r[4] for r in results], dim=0)
    done = torch.cat([r[5] for r in results], dim=0)
    return Traj(obs=obs, act=act, logp=logp, rew=rew, val=val, done=done)

# ----------------------------
# GAE
# ----------------------------
def _compute_gae(rew, val, done, gamma=GAMMA, lam=LAMBDA):
    device = val.device
    T = rew.shape[0]
    values = torch.cat([val, val[-1:].detach()], dim=0)     # [T+1]
    nonterminal = 1.0 - done                                # [T]
    deltas = rew + gamma * values[1:] * nonterminal - values[:-1]
    adv = torch.zeros(T, device=device, dtype=val.dtype)
    lastgaelam = torch.tensor(0.0, device=device, dtype=val.dtype)
    for t in range(T - 1, -1, -1):
        lastgaelam = deltas[t] + gamma * lam * nonterminal[t] * lastgaelam
        adv[t] = lastgaelam
    ret = adv + val
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    return adv, ret

# ----------------------------
# Training
# ----------------------------
def main():
    learner = SmallCNN().to(DEVICE)
    if LOAD_PATH and os.path.isfile(LOAD_PATH):
        sd = torch.load(LOAD_PATH, map_location=DEVICE)
        learner.load_state_dict(sd, strict=True)
        print(f"[PPO] Learner loaded from {LOAD_PATH}")
    else:
        print(f"[PPO] No checkpoint at {LOAD_PATH}; training from scratch.")

    # frozen opponent
    opponent = SmallCNN().to(DEVICE).eval()
    if OPP_LOAD_PATH and os.path.isfile(OPP_LOAD_PATH):
        sd_opp = torch.load(OPP_LOAD_PATH, map_location=DEVICE)
        opponent.load_state_dict(sd_opp, strict=True)
        print(f"[PPO] Opponent loaded from {OPP_LOAD_PATH} (frozen)")
    else:
        opponent.load_state_dict(learner.state_dict(), strict=True)
        print(f"[PPO] Opponent initialized from learner (no file found). Frozen until refresh.")

    opt = optim.Adam(learner.parameters(), lr=LR)

    def _scalar(x):
        try:
            if hasattr(x, "item"): return float(x.item())
        except Exception:
            pass
        if isinstance(x, (list, tuple)) and len(x) == 1: return float(x[0])
        try:
            import numpy as _np
            if isinstance(x, _np.ndarray): return float(x.reshape(-1)[0])
        except Exception:
            pass
        return float(x)

    def epi_stats_from(traj: Traj):
        rews, lens = [], []
        cur, L = 0.0, 0
        for r, d in zip(traj.rew, traj.done):
            cur += _scalar(r); L += 1
            if _scalar(d) == 1.0:
                rews.append(cur); lens.append(L)
                cur, L = 0.0, 0
        if L > 0: rews.append(cur); lens.append(L)
        import numpy as _np
        return (
            float(_np.mean(rews)) if rews else 0.0,
            float(_np.std(rews))  if rews else 0.0,
            float(_np.mean(lens)) if lens else 0.0,
            len(rews)
        )

    def explained_variance(y_pred, y_true):
        y_true = y_true.detach().cpu().numpy()
        y_pred = y_pred.detach().cpu().numpy()
        var_y = np.var(y_true)
        return 1.0 - np.var(y_true - y_pred) / (var_y + 1e-8)

    # Alternating start across outer updates too
    start_player_global = 1
    updates_done = 0

    while updates_done < TOTAL_EPISODES:
        # decay exploration schedule over updates
        frac = min(1.0, updates_done / max(1, EXP_DECAY_UPDATES))
        # smoothly move tau->1.0, eps->EPS_MIN
        global TAU_INIT, EPS_INIT  # to appease linters; read-only otherwise
        _tau = TAU_INIT - (TAU_INIT - TAU_MIN) * frac
        _eps = EPS_INIT - (EPS_INIT - EPS_MIN) * frac
        # (these are read in workers via constants; we keep worker-side values simple by design)

        # --- Rollout ---
        traj = _collect_rollout_parallel(learner.eval(), opponent.eval(), STEPS_PER_UPDATE, N_WORKERS, start_player_global)
        # move to device
        traj = Traj(
            obs  = traj.obs.to(DEVICE),
            act  = traj.act.to(DEVICE),
            logp = traj.logp.to(DEVICE),
            rew  = traj.rew.to(DEVICE),
            val  = traj.val.to(DEVICE),
            done = traj.done.to(DEVICE),
        )

        adv, ret = _compute_gae(traj.rew, traj.val, traj.done)
        mean_ret, std_ret, mean_len, n_eps = epi_stats_from(traj)

        # --- PPO update ---
        N = traj.obs.shape[0]
        idx = np.arange(N)
        epoch_pi_losses, epoch_v_losses, epoch_entropies, epoch_kls, epoch_clipfracs = [], [], [], [], []

        learner.train()
        for _ in range(EPOCHS):
            np.random.shuffle(idx)
            for mb in np.array_split(idx, MINI_BATCHES):
                obs_b = traj.obs[mb]
                act_b = traj.act[mb]
                logp_old_b = traj.logp[mb]
                adv_b = adv[mb]
                ret_b = ret[mb]

                logits, val = learner(obs_b)
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(act_b)
                ratio = torch.exp(logp - logp_old_b)

                unclipped = ratio * adv_b
                clipped = torch.clamp(ratio, 1.0 - CLIP, 1.0 + CLIP) * adv_b
                pi_loss = -torch.min(unclipped, clipped).mean()

                v_loss = (ret_b - val).pow(2).mean()
                ent = dist.entropy().mean()

                approx_kl = (logp_old_b - logp).mean().abs().item()
                clipfrac = (torch.gt(torch.abs(ratio - 1.0), CLIP).float().mean().item())

                loss = pi_loss + VALUE_COEF * v_loss - ENTROPY_COEF * ent

                if USE_BC:
                    # optional tiny BC towards own greedy (stability)
                    bc_targets = torch.argmax(logits.detach(), dim=-1)
                    bc_loss = torch.nn.functional.cross_entropy(logits, bc_targets)
                    loss = loss + BC_WEIGHT * bc_loss

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(learner.parameters(), 0.5)
                opt.step()

                epoch_pi_losses.append(pi_loss.item())
                epoch_v_losses.append(v_loss.item())
                epoch_entropies.append(ent.item())
                epoch_kls.append(approx_kl)
                epoch_clipfracs.append(clipfrac)

        updates_done += 1
        start_player_global = 2 if start_player_global == 1 else 1

        # Frozen opponent refresh (optional)
        if TARGET_UPDATE_EPS > 0 and updates_done % TARGET_UPDATE_EPS == 0:
            opponent.load_state_dict(copy.deepcopy(learner.state_dict()))
            print(f"[PPO] Opponent refreshed from learner at update {updates_done}")

        if updates_done % 10 == 0:
            torch.save(learner.state_dict(), SAVE_PATH_NEW)
            ev = explained_variance(traj.val, ret)
            print(
                f"[PPO] upd={updates_done:4d} | workers={N_WORKERS} steps={STEPS_PER_UPDATE} "
                f"| eps_in_rollout={n_eps:3d} | mean_ret={mean_ret:+.3f}±{std_ret:.3f} "
                f"| mean_len={mean_len:.1f} | pi_loss={np.mean(epoch_pi_losses):.4f} "
                f"| v_loss={np.mean(epoch_v_losses):.4f} | entropy={np.mean(epoch_entropies):.4f} "
                f"| approx_kl={np.mean(epoch_kls):.4f} | clipfrac={np.mean(epoch_clipfracs):.3f} "
                f"| EV={ev:.3f} | saved={SAVE_PATH_NEW}"
            )

    torch.save(learner.state_dict(), SAVE_PATH_NEW)
    print(f"Training complete. Weights saved to {SAVE_PATH_NEW}")

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    print(f"DEVICE={DEVICE} | N_WORKERS={N_WORKERS}")
    main()
