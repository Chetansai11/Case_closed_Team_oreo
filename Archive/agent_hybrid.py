import os
from flask import Flask, request, jsonify
from threading import Lock
from collections import deque

from case_closed_game import Game, Direction, GameResult

# Flask API server setup
app = Flask(__name__)

GLOBAL_GAME = Game()
LAST_POSTED_STATE = {}

game_lock = Lock()
 
PARTICIPANT = "ParticipantHybrid"
AGENT_NAME = "AgentHybrid"


@app.route("/", methods=["GET"])
def info():
    """Basic health/info endpoint used by the judge to check connectivity.

    Returns participant and agent_name (so Judge.check_latency can create Agent objects).
    """
    return jsonify({"participant": PARTICIPANT, "agent_name": AGENT_NAME}), 200


def _update_local_game_from_post(data: dict):
    """Update the local GLOBAL_GAME using the JSON posted by the judge.

    The judge posts a dictionary with keys matching the Judge.send_state payload
    (board, agent1_trail, agent2_trail, agent1_length, agent2_length, agent1_alive,
    agent2_alive, agent1_boosts, agent2_boosts, turn_count).
    """
    with game_lock:
        LAST_POSTED_STATE.clear()
        LAST_POSTED_STATE.update(data)

        if "board" in data:
            try:
                GLOBAL_GAME.board.grid = data["board"]
            except Exception:
                pass

        if "agent1_trail" in data:
            GLOBAL_GAME.agent1.trail = deque(tuple(p) for p in data["agent1_trail"]) 
        if "agent2_trail" in data:
            GLOBAL_GAME.agent2.trail = deque(tuple(p) for p in data["agent2_trail"]) 
        if "agent1_length" in data:
            GLOBAL_GAME.agent1.length = int(data["agent1_length"])
        if "agent2_length" in data:
            GLOBAL_GAME.agent2.length = int(data["agent2_length"])
        if "agent1_alive" in data:
            GLOBAL_GAME.agent1.alive = bool(data["agent1_alive"])
        if "agent2_alive" in data:
            GLOBAL_GAME.agent2.alive = bool(data["agent2_alive"])
        if "agent1_boosts" in data:
            GLOBAL_GAME.agent1.boosts_remaining = int(data["agent1_boosts"])
        if "agent2_boosts" in data:
            GLOBAL_GAME.agent2.boosts_remaining = int(data["agent2_boosts"])
        if "turn_count" in data:
            GLOBAL_GAME.turns = int(data["turn_count"])


@app.route("/send-state", methods=["POST"])
def receive_state():
    """Judge calls this to push the current game state to the agent server.

    The agent should update its local representation and return 200.
    """
    data = request.get_json()
    if not data:
        return jsonify({"error": "no json body"}), 400
    _update_local_game_from_post(data)
    return jsonify({"status": "state received"}), 200


# ============ HYBRID STRATEGY: COMBINES HEURISTIC + CHASE ============

def get_position_from_trail(trail):
    """Get current head position from trail."""
    if not trail or len(trail) == 0:
        return None
    return tuple(trail[-1])


def get_direction_from_trail(trail):
    """Calculate current direction from last two positions in trail."""
    if not trail or len(trail) < 2:
        return None
    
    prev = trail[-2]
    curr = trail[-1]
    
    dx = curr[0] - prev[0]
    dy = curr[1] - prev[1]
    
    # Handle torus wraparound (board is 20 wide, 18 tall)
    if abs(dx) > 10:
        dx = -1 if dx > 0 else 1
    if abs(dy) > 9:
        dy = -1 if dy > 0 else 1
    
    if dx == 1 and dy == 0:
        return "RIGHT"
    elif dx == -1 and dy == 0:
        return "LEFT"
    elif dy == 1 and dx == 0:
        return "DOWN"
    elif dy == -1 and dx == 0:
        return "UP"
    
    return "RIGHT"  # Default


def get_next_position(pos, direction, width=20, height=18):
    """Get next position given current position and direction (with torus wraparound)."""
    x, y = pos
    
    if direction == "UP":
        y = (y - 1) % height
    elif direction == "DOWN":
        y = (y + 1) % height
    elif direction == "LEFT":
        x = (x - 1) % width
    elif direction == "RIGHT":
        x = (x + 1) % width
    
    return (x, y)


def is_valid_move(current_dir, new_dir):
    """Check if new direction is not opposite to current direction."""
    opposites = {
        "UP": "DOWN",
        "DOWN": "UP",
        "LEFT": "RIGHT",
        "RIGHT": "LEFT"
    }
    return opposites.get(current_dir) != new_dir


def flood_fill_count(board, start_pos, width=20, height=18):
    """
    Count reachable empty cells using flood fill (BFS).
    Returns the number of reachable spaces from start_pos.
    FROM HEURISTIC AGENT.
    """
    if board[start_pos[1]][start_pos[0]] != 0:  # board[y][x]
        return 0
    
    visited = set()
    queue = deque([start_pos])
    visited.add(start_pos)
    count = 0
    
    # Limit search to avoid timeout (check up to 200 cells)
    max_iterations = 200
    iterations = 0
    
    while queue and iterations < max_iterations:
        iterations += 1
        x, y = queue.popleft()
        count += 1
        
        # Check all 4 directions
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nx = (x + dx) % width
            ny = (y + dy) % height
            
            if (nx, ny) not in visited and board[ny][nx] == 0:
                visited.add((nx, ny))
                queue.append((nx, ny))
    
    return count


def calculate_chase_score(my_pos, opp_pos, width=20, height=18):
    """
    Calculate how close we are to opponent (lower is better for chasing).
    FROM CHASE AGENT - Uses Manhattan distance with torus.
    """
    dx = abs(opp_pos[0] - my_pos[0])
    dy = abs(opp_pos[1] - my_pos[1])
    
    # Adjust for torus wraparound (choose shorter path)
    dx = min(dx, width - dx)
    dy = min(dy, height - dy)
    
    return dx + dy


def evaluate_direction_hybrid(board, my_pos, direction, my_trail, opp_trail, 
                               turn_count, width=20, height=18):
    """
    HYBRID EVALUATION: Combines spatial awareness (heuristic) with pursuit (chase).
    Returns a score where higher = better move.
    """
    next_pos = get_next_position(my_pos, direction, width, height)
    
    # Check if next position is occupied
    if board[next_pos[1]][next_pos[0]] != 0:
        return -10000  # Collision - extremely bad!
    
    # COMPONENT 1: SPATIAL AWARENESS (from Heuristic)
    # Count reachable spaces using flood fill
    reachable_spaces = flood_fill_count(board, next_pos, width, height)
    
    # COMPONENT 2: OPPONENT TRACKING (from Chase)
    if opp_trail and len(opp_trail) > 0:
        opp_pos = tuple(opp_trail[-1])
        distance_to_opp = calculate_chase_score(next_pos, opp_pos, width, height)
    else:
        distance_to_opp = 999  # Unknown opponent position
    
    # COMPONENT 3: TERRITORY COMPARISON
    # How much space do we have vs opponent?
    my_space = reachable_spaces
    if opp_trail and len(opp_trail) > 0:
        opp_pos = tuple(opp_trail[-1])
        if board[opp_pos[1]][opp_pos[0]] == 0:
            opp_space = flood_fill_count(board, opp_pos, width, height)
        else:
            opp_space = 0
    else:
        opp_space = 0
    
    space_advantage = my_space - opp_space
    
    # COMPONENT 4: FUTURE MOBILITY (from Heuristic)
    # Look ahead one step - how many options will we have?
    future_blocked = 0
    for future_dir in ["UP", "DOWN", "LEFT", "RIGHT"]:
        future_pos = get_next_position(next_pos, future_dir, width, height)
        if board[future_pos[1]][future_pos[0]] != 0:
            future_blocked += 1
    
    # COMPONENT 5: CENTER PREFERENCE (from Heuristic)
    center_x, center_y = width // 2, height // 2
    dist_to_center = abs(next_pos[0] - center_x) + abs(next_pos[1] - center_y)
    
    # ===== DYNAMIC SCORING BASED ON GAME PHASE =====
    
    # Calculate board occupancy
    empty_count = sum(row.count(0) for row in board)
    board_size = width * height
    occupancy = 1.0 - (empty_count / board_size)
    
    # Calculate trail length advantage
    my_length = len(my_trail) if my_trail else 0
    opp_length = len(opp_trail) if opp_trail else 0
    length_advantage = my_length - opp_length
    
    # PHASE 1: EARLY GAME (board < 30% full)
    if occupancy < 0.3:
        # Be AGGRESSIVE - combine chase with space control
        score = (
            reachable_spaces * 8 +          # Space important but not critical
            (25 - distance_to_opp) * 4 +     # Chase opponent (closer = better)
            space_advantage * 3 +            # Territory advantage
            (20 - dist_to_center) * 1 +      # Slight center preference
            (4 - future_blocked) * 5         # Keep mobility
        )
        
        # Bonus: If we're ahead, be more aggressive
        if length_advantage > 5:
            score += (25 - distance_to_opp) * 2  # Extra chase bonus
    
    # PHASE 2: MID GAME (board 30-60% full)
    elif occupancy < 0.6:
        # BALANCED - prioritize space but keep opponent in mind
        score = (
            reachable_spaces * 12 +          # Space very important
            space_advantage * 8 +            # Territory critical
            (4 - future_blocked) * 10 +      # Mobility crucial
            (25 - distance_to_opp) * 1       # Light chase pressure
        )
        
        # If we're losing space, be defensive
        if space_advantage < -20:
            score += reachable_spaces * 5  # Extra space bonus
        
        # If we're winning space, apply pressure
        if space_advantage > 20:
            score += (25 - distance_to_opp) * 3  # Chase bonus
    
    # PHASE 3: LATE GAME (board > 60% full)
    else:
        # DEFENSIVE - pure survival, maximize space
        score = (
            reachable_spaces * 20 +          # Space is everything!
            space_advantage * 15 +           # Territory critical
            (4 - future_blocked) * 15 +      # Mobility essential
            (distance_to_opp) * 2            # AVOID opponent (reversed!)
        )
        
        # Penalty for being too close in late game (risky)
        if distance_to_opp < 5:
            score -= 30
    
    # ADDITIONAL PENALTIES
    
    # Penalize if future is too constrained
    if future_blocked >= 3:
        score -= 50
    
    # Penalize edges in late game
    if occupancy > 0.5:
        if next_pos[0] in [0, 1, width-2, width-1] or next_pos[1] in [0, 1, height-2, height-1]:
            score -= 15
    
    return score


def should_use_boost_hybrid(my_trail, opp_trail, boosts_remaining, turn_count, 
                             reachable_spaces, board):
    """
    HYBRID BOOST LOGIC: Combines defensive (space) and aggressive (chase) triggers.
    """
    if boosts_remaining <= 0:
        return False
    
    # Calculate occupancy
    empty_count = sum(row.count(0) for row in board)
    board_size = len(board) * len(board[0])
    occupancy = 1.0 - (empty_count / board_size)
    
    # Calculate distances
    if my_trail and opp_trail:
        my_pos = get_position_from_trail(my_trail)
        opp_pos = get_position_from_trail(opp_trail)
        if my_pos and opp_pos:
            distance = calculate_chase_score(my_pos, opp_pos)
        else:
            distance = 999
    else:
        distance = 999
    
    # Territory comparison
    my_length = len(my_trail) if my_trail else 0
    opp_length = len(opp_trail) if opp_trail else 0
    
    # TRIGGER 1: Emergency (from Heuristic) - low space
    if reachable_spaces < 25:
        return True
    
    # TRIGGER 2: Aggressive chase (from Chase) - close and winning
    if occupancy < 0.4 and distance < 10 and my_length > opp_length:
        if boosts_remaining >= 2:
            return True
    
    # TRIGGER 3: Catch-up (from Chase) - behind in territory
    if opp_length > my_length + 8:
        return True
    
    # TRIGGER 4: Mid-game dominance (Hybrid) - press advantage
    if 0.3 < occupancy < 0.6 and my_length > opp_length + 10:
        if boosts_remaining >= 2 and turn_count < 150:
            return True
    
    # TRIGGER 5: Save last boost for late game
    if boosts_remaining == 1 and occupancy < 0.7:
        return False
    
    # TRIGGER 6: Use boost in mid-game if we have extras
    if 40 < turn_count < 120 and boosts_remaining >= 2 and occupancy < 0.5:
        return True
    
    return False


def decide_move(state, player_number, boosts_remaining):
    """
    HYBRID STRATEGY: Combines the best of Heuristic (spatial) and Chase (pursuit).
    
    Early Game (< 30% full): Aggressive - Chase opponent while claiming space
    Mid Game (30-60% full):  Balanced - Prioritize space, light pressure
    Late Game (> 60% full):  Defensive - Pure survival, maximize space
    """
    # Extract game state
    board = state.get("board", [])
    turn_count = state.get("turn_count", 0)
    
    if player_number == 1:
        my_trail = state.get("agent1_trail", [])
        opp_trail = state.get("agent2_trail", [])
    else:
        my_trail = state.get("agent2_trail", [])
        opp_trail = state.get("agent1_trail", [])
    
    # Get current position and direction
    my_pos = get_position_from_trail(my_trail)
    current_dir = get_direction_from_trail(my_trail)
    
    if not my_pos or not board:
        return "RIGHT"  # Fallback
    
    # Evaluate all valid directions using hybrid scoring
    directions = ["UP", "DOWN", "LEFT", "RIGHT"]
    scores = {}
    
    for direction in directions:
        if not is_valid_move(current_dir, direction):
            continue  # Skip opposite direction
        
        score = evaluate_direction_hybrid(
            board, my_pos, direction, my_trail, opp_trail, turn_count
        )
        scores[direction] = score
    
    # Choose best direction
    if not scores:
        # Emergency: all directions blocked, try current direction
        best_direction = current_dir
        best_score = -10000
    else:
        best_direction = max(scores, key=scores.get)
        best_score = scores[best_direction]
        
        # If best move leads to collision, try to find any non-collision move
        if best_score < -5000:
            for direction, score in scores.items():
                if score > -5000:
                    best_direction = direction
                    best_score = score
                    break
    
    # Decide on boost usage with hybrid logic
    best_next_pos = get_next_position(my_pos, best_direction)
    if board[best_next_pos[1]][best_next_pos[0]] == 0:
        reachable = flood_fill_count(board, best_next_pos)
    else:
        reachable = 0
    
    use_boost = should_use_boost_hybrid(
        my_trail, opp_trail, boosts_remaining, turn_count, reachable, board
    )
    
    # Return move
    if use_boost:
        return f"{best_direction}:BOOST"
    else:
        return best_direction


@app.route("/send-move", methods=["GET"])
def send_move():
    """Judge calls this (GET) to request the agent's move for the current tick.

    Query params the judge sends (optional): player_number, attempt_number,
    random_moves_left, turn_count. Agents can use this to decide.
    
    Return format: {"move": "DIRECTION"} or {"move": "DIRECTION:BOOST"}
    where DIRECTION is UP, DOWN, LEFT, or RIGHT
    and :BOOST is optional to use a speed boost (move twice)
    """
    player_number = request.args.get("player_number", default=1, type=int)

    with game_lock:
        state = dict(LAST_POSTED_STATE)   
        my_agent = GLOBAL_GAME.agent1 if player_number == 1 else GLOBAL_GAME.agent2
        boosts_remaining = my_agent.boosts_remaining
   
    # -----------------hybrid strategy-------------------
    move = decide_move(state, player_number, boosts_remaining)
    # ---------------------------------------------------

    return jsonify({"move": move}), 200


@app.route("/end", methods=["POST"])
def end_game():
    """Judge notifies agent that the match finished and provides final state.

    We update local state for record-keeping and return OK.
    """
    data = request.get_json()
    if data:
        _update_local_game_from_post(data)
    return jsonify({"status": "acknowledged"}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5008"))
    app.run(host="0.0.0.0", port=port, debug=False)

