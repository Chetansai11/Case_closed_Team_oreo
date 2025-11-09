# train_ppo_parallel.py
# PPO with parallel rollout collection vs a HYBRID opponent (no judge/HTTP).
import os, random, multiprocessing as mp
from dataclasses import dataclass
from typing import List, Tuple
from collections import deque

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
TOTAL_EPISODES   = 1000            # increase for stronger play
STEPS_PER_UPDATE = 4096           # total rollout steps per PPO update (split across workers)
N_WORKERS        = max(1, (mp.cpu_count() // 2))
MINI_BATCHES     = 4
EPOCHS           = 8
GAMMA            = 0.995
LAMBDA           = 0.95
CLIP             = 0.2
LR               = 3e-4
ENTROPY_COEF     = 0.01
VALUE_COEF       = 0.5

# Checkpointing
LOAD_PATH        = "ppo_phase5.pt"     # <- set to your existing weights to resume
SAVE_PATH        = "ppo_phase6.pt"     # <- new save path for continued training

# Behavior Cloning (heuristic guidance)
BC_WEIGHT_INIT   = 0.5     # start with gentle guidance; try 0.3–1.0
BC_WEIGHT_MIN    = 0.05
BC_DECAY_PER_EP  = 0.002   # subtract per PPO outer-epoch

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
OPPOSITE = {"UP":"DOWN","DOWN":"UP","LEFT":"RIGHT","RIGHT":"LEFT"}
# helpers to map between action index and (dir_str, boost)
ACT2TUP = ACTIONS
TUP2ACT = {t: i for i, t in enumerate(ACT2TUP)}

# ----------------------------
# Observations
# ----------------------------
def _obs_from_game(game, as_player: int):
    """
    Build (7,H,W): board occupancy, my head, opp head, and four broadcast scalars.
    """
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

    head_my[my_head[1]][my_head[0]] = 1.0
    head_opp[opp_head[1]][opp_head[0]] = 1.0

    s1 = np.full_like(grid, my_boosts / 3.0, dtype=np.float32)
    s2 = np.full_like(grid, min(my_len, 200) / 200.0, dtype=np.float32)
    s3 = np.full_like(grid, min(opp_len, 200) / 200.0, dtype=np.float32)
    s4 = np.full_like(grid, min(game.turns, 200) / 200.0, dtype=np.float32)

    obs = np.stack([grid, head_my, head_opp, s1, s2, s3, s4], axis=0)
    return obs  # (7,H,W)

# ----------------------------
# HYBRID opponent (ported from your Flask agent, in-process)
# ----------------------------
def _dir_enum_to_str(direction_enum):
    for k, v in DIR_MAP.items():
        if v == direction_enum:
            return k
    return None

def _get_head(agent):
    return tuple(agent.trail[-1]) if agent.trail else None

def _get_next_position(pos, direction, width, height):
    x, y = pos
    if direction == "UP":    y = (y - 1) % height
    elif direction == "DOWN":y = (y + 1) % height
    elif direction == "LEFT":x = (x - 1) % width
    else:                    x = (x + 1) % width
    return (x, y)

def _flood_fill_count(grid, start_pos, W, H, max_iterations=200):
    if grid[start_pos[1]][start_pos[0]] != 0:  # blocked
        return 0
    visited = set([start_pos])
    q = deque([start_pos])
    count, it = 0, 0
    while q and it < max_iterations:
        it += 1
        x, y = q.popleft()
        count += 1
        for dx, dy in [(0,1),(0,-1),(1,0),(-1,0)]:
            nx = (x + dx) % W
            ny = (y + dy) % H
            if (nx, ny) not in visited and grid[ny][nx] == 0:
                visited.add((nx, ny))
                q.append((nx, ny))
    return count

def _torus_manhattan(a, b, W, H):
    dx = abs(b[0] - a[0]); dy = abs(b[1] - a[1])
    dx = min(dx, W - dx);   dy = min(dy, H - dy)
    return dx + dy

def _evaluate_direction_hybrid(grid, my_pos, direction, my_trail, opp_trail, turn_count, W, H):
    next_pos = _get_next_position(my_pos, direction, W, H)
    if grid[next_pos[1]][next_pos[0]] != 0:
        return -1e9  # collision

    reachable_spaces = _flood_fill_count(grid, next_pos, W, H)

    if opp_trail and len(opp_trail) > 0:
        opp_pos = tuple(opp_trail[-1])
        distance_to_opp = _torus_manhattan(next_pos, opp_pos, W, H)
    else:
        distance_to_opp = 999

    my_space = reachable_spaces
    if opp_trail and len(opp_trail) > 0:
        opp_pos = tuple(opp_trail[-1])
        opp_space = _flood_fill_count(grid, opp_pos, W, H) if grid[opp_pos[1]][opp_pos[0]] == 0 else 0
    else:
        opp_space = 0
    space_advantage = my_space - opp_space

    future_blocked = 0
    for d2 in ["UP", "DOWN", "LEFT", "RIGHT"]:
        fpos = _get_next_position(next_pos, d2, W, H)
        if grid[fpos[1]][fpos[0]] != 0:
            future_blocked += 1

    center_x, center_y = W//2, H//2
    dist_to_center = abs(next_pos[0] - center_x) + abs(next_pos[1] - center_y)

    empty_count = sum(row.count(0) for row in grid)
    board_size = W * H
    occupancy = 1.0 - (empty_count / board_size)

    my_length = len(my_trail) if my_trail else 0
    opp_length = len(opp_trail) if opp_trail else 0
    length_advantage = my_length - opp_length

    if occupancy < 0.3:
        score = (
            reachable_spaces * 8 +
            (25 - distance_to_opp) * 4 +
            space_advantage * 3 +
            (20 - dist_to_center) * 1 +
            (4 - future_blocked) * 5
        )
        if length_advantage > 5:
            score += (25 - distance_to_opp) * 2
    elif occupancy < 0.6:
        score = (
            reachable_spaces * 12 +
            space_advantage * 8 +
            (4 - future_blocked) * 10 +
            (25 - distance_to_opp) * 1
        )
        if space_advantage < -20:
            score += reachable_spaces * 5
        if space_advantage > 20:
            score += (25 - distance_to_opp) * 3
    else:
        score = (
            reachable_spaces * 20 +
            space_advantage * 15 +
            (4 - future_blocked) * 15 +
            (distance_to_opp) * 2
        )
        if distance_to_opp < 5:
            score -= 30

    if future_blocked >= 3:
        score -= 50
    if occupancy > 0.5:
        if next_pos[0] in [0,1,W-2,W-1] or next_pos[1] in [0,1,H-2,H-1]:
            score -= 15

    return score

def _should_use_boost_hybrid(my_trail, opp_trail, boosts_remaining, turn_count, reachable_spaces, grid, W, H):
    if boosts_remaining <= 0:
        return False
    empty_count = sum(row.count(0) for row in grid)
    occupancy = 1.0 - (empty_count / (W * H))

    if my_trail and opp_trail:
        my_pos = tuple(my_trail[-1])
        opp_pos = tuple(opp_trail[-1])
        distance = _torus_manhattan(my_pos, opp_pos, W, H)
    else:
        distance = 999

    my_length = len(my_trail) if my_trail else 0
    opp_length = len(opp_trail) if opp_trail else 0

    if reachable_spaces < 25:
        return True
    if occupancy < 0.4 and distance < 10 and my_length > opp_length and boosts_remaining >= 2:
        return True
    if opp_length > my_length + 8:
        return True
    if 0.3 < occupancy < 0.6 and my_length > opp_length + 10 and boosts_remaining >= 2 and turn_count < 150:
        return True
    if boosts_remaining == 1 and occupancy < 0.7:
        return False
    if 40 < turn_count < 120 and boosts_remaining >= 2 and occupancy < 0.5:
        return True
    return False

def _hybrid_opponent_move(game, as_player: int):
    """
    Returns (dir_enum, use_boost) using the hybrid strategy for the OPPONENT.
    """
    opp = game.agent2 if as_player == 1 else game.agent1
    me  = game.agent1 if as_player == 1 else game.agent2
    W, H = game.board.width, game.board.height
    grid = game.board.grid

    cur = _dir_enum_to_str(opp.direction)
    dirs = ["UP","RIGHT","DOWN","LEFT"]
    if cur in OPPOSITE:
        dirs = [d for d in dirs if d != OPPOSITE[cur]] or dirs

    my_head  = _get_head(opp)
    opp_head = _get_head(me)

    my_trail  = list(opp.trail)
    opp_trail = list(me.trail)

    cand = []
    for d in dirs:
        s = _evaluate_direction_hybrid(grid, my_head, d, my_trail, opp_trail, game.turns, W, H)
        if s > -1e9:
            cand.append((s, d))
    if not cand:
        for d in ["UP","RIGHT","DOWN","LEFT"]:
            s = _evaluate_direction_hybrid(grid, my_head, d, my_trail, opp_trail, game.turns, W, H)
            if s > -1e9:
                cand.append((s, d))
    if not cand:
        d = cur if cur in ["UP","RIGHT","DOWN","LEFT"] else "RIGHT"
        return DIR_MAP[d], False

    cand.sort(key=lambda t: (-t[0], t[1]))
    best_dir = cand[0][1]

    next_pos = _get_next_position(my_head, best_dir, W, H)
    reachable = _flood_fill_count(grid, next_pos, W, H)
    use_boost = _should_use_boost_hybrid(my_trail, opp_trail, opp.boosts_remaining, game.turns, reachable, grid, W, H)

    return DIR_MAP[best_dir], use_boost

def _hybrid_best_for_me(game, as_player: int):
    """
    Returns (dir_enum, use_boost, score) for the *learning agent* using the same Hybrid scoring.
    """
    me  = game.agent1 if as_player == 1 else game.agent2
    opp = game.agent2 if as_player == 1 else game.agent1
    W, H = game.board.width, game.board.height
    grid = game.board.grid

    cur = _dir_enum_to_str(me.direction)
    dirs = ["UP", "RIGHT", "DOWN", "LEFT"]
    my_head  = _get_head(me)
    my_trail = list(me.trail)
    opp_trail = list(opp.trail)

    cand = []
    for d in dirs:
        s = _evaluate_direction_hybrid(grid, my_head, d, my_trail, opp_trail, game.turns, W, H)
        if s > -1e9:
            cand.append((s, d))
    if not cand:
        d = cur if cur in dirs else "RIGHT"
        return DIR_MAP[d], False, -1e9

    cand.sort(key=lambda t: (-t[0], t[1]))
    best_dir = cand[0][1]

    next_pos = _get_next_position(my_head, best_dir, W, H)
    reachable = _flood_fill_count(grid, next_pos, W, H)
    use_boost = _should_use_boost_hybrid(my_trail, opp_trail, me.boosts_remaining, game.turns, reachable, grid, W, H)
    return DIR_MAP[best_dir], use_boost, cand[0][0]

def _unsafe_action_mask_for_me(game, as_player: int):
    """
    Boolean mask over 8 actions marking moves that immediately collide.
    True => UNSAFE (mask out). Safe => False.
    """
    me  = game.agent1 if as_player == 1 else game.agent2
    head = _get_head(me)
    W, H = game.board.width, game.board.height
    grid = game.board.grid

    mask = [False] * len(ACTIONS)
    for i, (dir_str, boost) in enumerate(ACTIONS):
        # simulate first step
        nx, ny = _get_next_position(head, dir_str, W, H)
        if grid[ny][nx] != 0:
            mask[i] = True
            continue
        if boost:
            # simulate the second step too
            nx2, ny2 = _get_next_position((nx, ny), dir_str, W, H)
            if grid[ny2][nx2] != 0:
                mask[i] = True
    return mask

# ----------------------------
# Reward shaping (area control & trapping)
# ----------------------------
VEC = {"UP": (0, -1), "RIGHT": (1, 0), "DOWN": (0, 1), "LEFT": (-1, 0)}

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

# Tunables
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
    heur_act: torch.Tensor   # heuristic action index labels

# ----------------------------
# Collectors
# ----------------------------
def _collect_rollout_worker(args):
    policy_state_dict, steps = args
    local = SmallCNN().to("cpu").eval()
    local.load_state_dict(policy_state_dict)

    obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []
    heur_act_buf = []

    game = Game()
    as_player = 1 if random.random() < 0.5 else 2
    game.reset()

    def _obs():
        o = _obs_from_game(game, as_player)
        return torch.tensor(o, dtype=torch.float32).unsqueeze(0)  # 1,C,H,W

    prev_len_my = game.agent1.length if as_player == 1 else game.agent2.length
    prev_len_opp = game.agent2.length if as_player == 1 else game.agent1.length

    obs_t = _obs()
    with torch.no_grad():
        for _ in range(steps):
            # policy forward
            logits, value = local(obs_t)

            # heuristic target for our agent (label for BC loss)
            h_dir_enum, h_boost, _ = _hybrid_best_for_me(game, as_player)
            h_dir_str = _dir_enum_to_str(h_dir_enum)
            h_idx = TUP2ACT[(h_dir_str, h_boost)]
            heur_act_buf.append(torch.tensor([h_idx], dtype=torch.long))

            # action masking (avoid immediate collisions)
            unsafe = _unsafe_action_mask_for_me(game, as_player)
            very_neg = torch.tensor(-1e9, dtype=logits.dtype)
            mask_add = torch.zeros_like(logits)
            for i, bad in enumerate(unsafe):
                if bad:
                    mask_add[0, i] = very_neg

            # small heuristic bump toward the chosen direction (+/- boost)
            HEUR_BUMP = 0.5  # try 0.2–1.0
            bump = torch.zeros_like(logits)
            bump[0, TUP2ACT[(h_dir_str, False)]] += HEUR_BUMP
            bump[0, TUP2ACT[(h_dir_str, True )]] += HEUR_BUMP

            final_logits = logits + mask_add + bump
            dist = torch.distributions.Categorical(logits=final_logits)
            act = dist.sample()
            logp = dist.log_prob(act)

            # our action vs HYBRID opponent
            my_dir_str, my_boost = ACTIONS[int(act.item())]
            my_dir = DIR_MAP[my_dir_str]
            opp_dir, opp_boost = _hybrid_opponent_move(game, as_player)

            if as_player == 1:
                result = game.step(my_dir, opp_dir, my_boost, opp_boost)
            else:
                result = game.step(opp_dir, my_dir, opp_boost, my_boost)

            done = (result is not None)
            r = _reward(game, as_player, result, prev_len_my, prev_len_opp)

            # store step
            obs_buf.append(obs_t.squeeze(0))
            act_buf.append(act)
            logp_buf.append(logp)
            val_buf.append(value.squeeze(0))
            rew_buf.append(torch.tensor([r], dtype=torch.float32))
            done_buf.append(torch.tensor([1.0 if done else 0.0], dtype=torch.float32))

            if done:
                game = Game()
                as_player = 1 if random.random() < 0.5 else 2
                game.reset()
                prev_len_my = game.agent1.length if as_player == 1 else game.agent2.length
                prev_len_opp = game.agent2.length if as_player == 1 else game.agent1.length
            else:
                prev_len_my = game.agent1.length if as_player == 1 else game.agent2.length
                prev_len_opp = game.agent2.length if as_player == 1 else game.agent1.length

            obs_t = _obs()

    return (
        torch.stack(obs_buf),
        torch.stack(act_buf).squeeze(-1),
        torch.stack(logp_buf),
        torch.cat(rew_buf),
        torch.stack(val_buf),
        torch.cat(done_buf),
        torch.cat(heur_act_buf).squeeze(-1),
    )

def _collect_rollout_parallel(policy: SmallCNN, steps: int, n_workers: int) -> Traj:
    per = max(1, steps // n_workers)
    extras = steps % n_workers
    chunks = [per + (1 if i < extras else 0) for i in range(n_workers) if per + (i < extras) > 0]
    if not chunks:
        return _collect_rollout_single(policy, steps)

    state_dict_cpu = {k: v.cpu() for k, v in policy.state_dict().items()}
    with mp.Pool(processes=len(chunks)) as pool:
        results = pool.map(_collect_rollout_worker, [(state_dict_cpu, c) for c in chunks])

    obs  = torch.cat([r[0] for r in results], dim=0)
    act  = torch.cat([r[1] for r in results], dim=0)
    logp = torch.cat([r[2] for r in results], dim=0)
    rew  = torch.cat([r[3] for r in results], dim=0)
    val  = torch.cat([r[4] for r in results], dim=0)
    done = torch.cat([r[5] for r in results], dim=0)
    heur = torch.cat([r[6] for r in results], dim=0)
    return Traj(obs=obs, act=act, logp=logp, rew=rew, val=val, done=done, heur_act=heur)

def _collect_rollout_single(policy: SmallCNN, steps: int) -> Traj:
    obs_buf, act_buf, logp_buf, rew_buf, val_buf, done_buf = [], [], [], [], [], []
    heur_act_buf = []

    game = Game()
    as_player = 1 if random.random() < 0.5 else 2
    game.reset()

    obs = _obs_from_game(game, as_player)
    obs_t = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)

    prev_len_my = game.agent1.length if as_player == 1 else game.agent2.length
    prev_len_opp = game.agent2.length if as_player == 1 else game.agent1.length

    with torch.no_grad():
        for _ in range(steps):
            logits, value = policy(obs_t)

            # heuristic target (label)
            h_dir_enum, h_boost, _ = _hybrid_best_for_me(game, as_player)
            h_dir_str = _dir_enum_to_str(h_dir_enum)
            h_idx = TUP2ACT[(h_dir_str, h_boost)]
            heur_act_buf.append(torch.tensor([h_idx], dtype=torch.long))

            # immediate-collision mask
            unsafe = _unsafe_action_mask_for_me(game, as_player)
            very_neg = torch.tensor(-1e9, dtype=logits.dtype, device=logits.device)
            mask_add = torch.zeros_like(logits)
            for i, bad in enumerate(unsafe):
                if bad:
                    mask_add[0, i] = very_neg

            # heuristic bump
            HEUR_BUMP = 0.5
            bump = torch.zeros_like(logits)
            bump[0, TUP2ACT[(h_dir_str, False)]] += HEUR_BUMP
            bump[0, TUP2ACT[(h_dir_str, True )]] += HEUR_BUMP

            final_logits = logits + mask_add + bump
            dist = torch.distributions.Categorical(logits=final_logits)
            act = dist.sample()
            logp = dist.log_prob(act)

            my_dir_str, my_boost = ACTIONS[int(act.item())]
            my_dir = DIR_MAP[my_dir_str]
            opp_dir, opp_boost = _hybrid_opponent_move(game, as_player)

            if as_player == 1:
                result = game.step(my_dir, opp_dir, my_boost, opp_boost)
            else:
                result = game.step(opp_dir, my_dir, opp_boost, my_boost)

            done = (result is not None)
            r = _reward(game, as_player, result, prev_len_my, prev_len_opp)

            obs_buf.append(obs_t.squeeze(0).cpu())
            act_buf.append(act.cpu())
            logp_buf.append(logp.cpu())
            val_buf.append(value.squeeze(0).cpu())
            rew_buf.append(torch.tensor([r], dtype=torch.float32))
            done_buf.append(torch.tensor([1.0 if done else 0.0], dtype=torch.float32))

            if done:
                game = Game()
                as_player = 1 if random.random() < 0.5 else 2
                game.reset()
                prev_len_my = game.agent1.length if as_player == 1 else game.agent2.length
                prev_len_opp = game.agent2.length if as_player == 1 else game.agent1.length
            else:
                prev_len_my = game.agent1.length if as_player == 1 else game.agent2.length
                prev_len_opp = game.agent2.length if as_player == 1 else game.agent1.length

            obs = _obs_from_game(game, as_player)
            obs_t = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)

    return Traj(
        obs=torch.stack(obs_buf),
        act=torch.stack(act_buf).squeeze(-1),
        logp=torch.stack(logp_buf),
        rew=torch.cat(rew_buf),
        val=torch.stack(val_buf),
        done=torch.cat(done_buf),
        heur_act=torch.cat(heur_act_buf).squeeze(-1),
    )

# ----------------------------
# GAE (device-safe)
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
    policy = SmallCNN().to(DEVICE)

    # Resume from checkpoint
    if LOAD_PATH and os.path.isfile(LOAD_PATH):
        sd = torch.load(LOAD_PATH, map_location=DEVICE)
        policy.load_state_dict(sd, strict=True)
        print(f"[PPO] Loaded existing weights from {LOAD_PATH}")
    else:
        print(f"[PPO] No checkpoint found at {LOAD_PATH}; training from scratch.")

    opt = optim.Adam(policy.parameters(), lr=LR)

    # helpers
    def _scalar(x):
        try:
            if hasattr(x, "item"):
                return float(x.item())
        except Exception:
            pass
        if isinstance(x, (list, tuple)) and len(x) == 1:
            return float(x[0])
        try:
            import numpy as _np
            if isinstance(x, _np.ndarray):
                return float(x.reshape(-1)[0])
        except Exception:
            pass
        return float(x)

    def epi_stats_from(traj: Traj):
        rews, lens = [], []
        cur, L = 0.0, 0
        for r, d in zip(traj.rew, traj.done):
            cur += _scalar(r)
            L += 1
            if _scalar(d) == 1.0:
                rews.append(cur); lens.append(L)
                cur, L = 0.0, 0
        if L > 0:
            rews.append(cur); lens.append(L)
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

    total_eps = 0
    while total_eps < TOTAL_EPISODES:
        # ---- Parallel rollout collection (CPU workers) ----
        traj = _collect_rollout_parallel(policy, STEPS_PER_UPDATE, N_WORKERS)

        # Move to DEVICE only for optimization
        traj = Traj(
            obs = traj.obs.to(DEVICE),
            act = traj.act.to(DEVICE),
            logp = traj.logp.to(DEVICE),
            rew = traj.rew.to(DEVICE),
            val = traj.val.to(DEVICE),
            done = traj.done.to(DEVICE),
            heur_act = traj.heur_act.to(DEVICE),
        )

        adv, ret = _compute_gae(traj.rew, traj.val, traj.done)

        # rollout stats (pre-update)
        mean_ret, std_ret, mean_len, n_eps = epi_stats_from(traj)
        bc_w = BC_WEIGHT_INIT

        # ---- PPO update (sequential) ----
        N = traj.obs.shape[0]
        idx = np.arange(N)
        epoch_pi_losses, epoch_v_losses, epoch_entropies, epoch_kls, epoch_clipfracs = [], [], [], [], []

        for _ in range(EPOCHS):
            np.random.shuffle(idx)
            for mb in np.array_split(idx, MINI_BATCHES):
                obs_b = traj.obs[mb]
                act_b = traj.act[mb]
                logp_old_b = traj.logp[mb]
                adv_b = adv[mb]
                ret_b = ret[mb]
                heur_b = traj.heur_act[mb]

                logits, val = policy(obs_b)
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(act_b)
                ratio = torch.exp(logp - logp_old_b)

                # PPO clipped policy loss
                unclipped = ratio * adv_b
                clipped = torch.clamp(ratio, 1.0 - CLIP, 1.0 + CLIP) * adv_b
                pi_loss = -torch.min(unclipped, clipped).mean()

                # value loss
                v_loss = (ret_b - val).pow(2).mean()

                # entropy bonus
                ent = dist.entropy().mean()

                # diagnostics
                approx_kl = (logp_old_b - logp).mean().abs().item()
                clipfrac = (torch.gt(torch.abs(ratio - 1.0), CLIP).float().mean().item())

                # Behavior Cloning auxiliary loss to mimic heuristic (safety guidance)
                bc_loss = torch.nn.functional.cross_entropy(logits, heur_b)

                loss = pi_loss + VALUE_COEF * v_loss - ENTROPY_COEF * ent + bc_w * bc_loss

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()

                epoch_pi_losses.append(pi_loss.item())
                epoch_v_losses.append(v_loss.item())
                epoch_entropies.append(ent.item())
                epoch_kls.append(approx_kl)
                epoch_clipfracs.append(clipfrac)

        total_eps += 1
        bc_w = max(BC_WEIGHT_MIN, bc_w - BC_DECAY_PER_EP)

        if total_eps % 10 == 0:
            torch.save(policy.state_dict(), SAVE_PATH)
            ev = explained_variance(traj.val, ret)
            print(
                f"[PPO] ep={total_eps:4d} "
                f"| workers={N_WORKERS} steps={STEPS_PER_UPDATE} "
                f"| episodes_in_rollout={n_eps:3d} "
                f"| mean_ret={mean_ret:+.3f}±{std_ret:.3f} "
                f"| mean_len={mean_len:.1f} "
                f"| pi_loss={np.mean(epoch_pi_losses):.4f} "
                f"| v_loss={np.mean(epoch_v_losses):.4f} "
                f"| entropy={np.mean(epoch_entropies):.4f} "
                f"| approx_kl={np.mean(epoch_kls):.4f} "
                f"| clipfrac={np.mean(epoch_clipfracs):.3f} "
                f"| EV={ev:.3f} "
                f"| saved={SAVE_PATH}"
            )

    torch.save(policy.state_dict(), SAVE_PATH)
    print(f"Training complete. Weights saved to {SAVE_PATH}")

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)  # needed on Windows
    print(f"DEVICE={DEVICE}  |  N_WORKERS={N_WORKERS}")
    main()
