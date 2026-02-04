import heapq

# Global A* call limit (set to None for unlimited)
A_STAR_CALL_LIMIT = None
A_STAR_CALLS = 0


class AStarCallLimitExceeded(RuntimeError):
    pass


def reset_a_star_call_counter(limit=None):
    global A_STAR_CALLS, A_STAR_CALL_LIMIT
    A_STAR_CALLS = 0
    if limit is not None:
        A_STAR_CALL_LIMIT = limit


def move(loc, dir):
    directions = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    return loc[0] + directions[dir][0], loc[1] + directions[dir][1]


def move_joint_state(locs, dir):
    new_locs = []
    directions = [(0, -1), (1, 0), (0, 1), (-1, 0), (0, 0)]
    for i in range(len(locs)):
        dx, dy = directions[dir[i]]
        new_locs.append((locs[i][0] + dx, locs[i][1] + dy))

    return new_locs


def generate_motions_recursive(num_agents, cur_agent):
    directions = [(0, -1), (1, 0), (0, 1), (-1, 0), (0, 0)]

    joint_state_motions = []
    if cur_agent == num_agents:
        return [[]]

    next_motions = generate_motions_recursive(num_agents, cur_agent + 1)
    for dir_idx in range(len(directions)):
        for tail in next_motions:
            joint_state_motions.append([dir_idx] + tail)

    return joint_state_motions


def is_valid_motion(old_loc, new_loc):
    ##############################
    # Task 1.3/1.4: Check if a move from old_loc to new_loc is valid
    # Check if two agents are in the same location (vertex collision)
    if len(set(new_loc)) != len(new_loc):
        return False

    # Check edge collision
    for i in range(len(old_loc)):
        for j in range(i + 1, len(old_loc)):
            if old_loc[i] == new_loc[j] and old_loc[j] == new_loc[i]:
                return False

    return True


def get_sum_of_cost(paths):
    rst = 0
    if paths is None:
        return -1
    for path in paths:
        rst += len(path) - 1
    return rst


def compute_heuristics(my_map, goal):
    # Use Dijkstra to build a shortest-path tree rooted at the goal location
    open_list = []
    closed_list = dict()
    root = {'loc': goal, 'cost': 0}
    heapq.heappush(open_list, (root['cost'], goal, root))
    closed_list[goal] = root
    while len(open_list) > 0:
        (cost, loc, curr) = heapq.heappop(open_list)
        for dir in range(4):
            child_loc = move(loc, dir)
            child_cost = cost + 1
            if child_loc[0] < 0 or child_loc[0] >= len(my_map) \
                    or child_loc[1] < 0 or child_loc[1] >= len(my_map[0]):
                continue
            if my_map[child_loc[0]][child_loc[1]]:
                continue
            child = {'loc': child_loc, 'cost': child_cost}
            if child_loc in closed_list:
                existing_node = closed_list[child_loc]
                if existing_node['cost'] > child_cost:
                    closed_list[child_loc] = child
                    heapq.heappush(open_list, (child_cost, child_loc, child))
            else:
                closed_list[child_loc] = child
                heapq.heappush(open_list, (child_cost, child_loc, child))

    # build the heuristics table
    h_values = dict()
    for loc, node in closed_list.items():
        h_values[loc] = node['cost']
    return h_values


def build_constraint_table(constraints, agent):
    ##############################
    # Task 1.2/1.3/1.4: Return a table that constrains the list of constraints of
    #               the given agent for each time step. The table can be used
    #               for a more efficient constraint violation check in the 
    #               is_constrained function.

    constraint_table = {}
    for constraint in constraints:
        if constraint['agent'] != agent:
            continue
        timestep = constraint['timestep']
        if timestep not in constraint_table:
            constraint_table[timestep] = []
        constraint_table[timestep].append(constraint['loc'])
    return constraint_table


def get_location(path, time):
    if time < 0:
        return path[0]
    elif time < len(path):
        return path[time]
    else:
        return path[-1]  # wait at the goal location


def get_path(goal_node):
    path = []
    curr = goal_node
    while curr is not None:
        path.append(curr['loc'])
        curr = curr['parent']
    path.reverse()
    return path


def is_constrained(curr_loc, next_loc, next_time, constraint_table):
    ##############################
    # Task 1.2/1.3/1.4: Check if a move from curr_loc to next_loc at time step next_time violates
    #               any given constraint. For efficiency the constraints are indexed in a constraint_table
    #               by time step, see build_constraint_table.

    if next_time not in constraint_table:
        return False
    for loc in constraint_table[next_time]:
        if len(loc) == 1:
            if loc[0] == next_loc:
                return True
        elif len(loc) == 2:
            if loc[0] == curr_loc and loc[1] == next_loc:
                return True
    return False


def push_node(open_list, node):
    heapq.heappush(open_list, (node['g_val'] + node['h_val'], node['h_val'], node['loc'], node))


def pop_node(open_list):
    _, _, _, curr = heapq.heappop(open_list)
    return curr


def compare_nodes(n1, n2):
    """Return true is n1 is better than n2."""
    return n1['g_val'] + n1['h_val'] < n2['g_val'] + n2['h_val']


def in_map(map, loc):
    if loc[0] >= len(map) or loc[1] >= len(map[0]) or min(loc) < 0:
        return False
    else:
        return True


def all_in_map(map, locs):
    for loc in locs:
        if not in_map(map, loc):
            return False
    return True


def a_star(my_map, start_loc, goal_loc, h_values, agent, constraints):
    """ my_map      - binary obstacle map
        start_loc   - start position
        goal_loc    - goal position
        h_values    - precomputed heuristic values for each location on the map
        agent       - the agent that is being re-planned
        constraints - constraints defining where robot should or cannot go at each timestep
    """

    ##############################
    # Task 1.2/1.3/1.4: Extend the A* search to search in the space-time domain
    #           rather than space domain, only.
    global A_STAR_CALLS, A_STAR_CALL_LIMIT
    A_STAR_CALLS += 1
    if A_STAR_CALL_LIMIT is not None and A_STAR_CALLS > A_STAR_CALL_LIMIT:
        raise AStarCallLimitExceeded("A* call limit exceeded")

    open_list = []
    closed_list = dict()
    constraint_table = build_constraint_table(constraints, agent)
    earliest_goal_timestep = 0
    for timestep, locs in constraint_table.items():
        for loc in locs:
            if len(loc) == 1 and loc[0] == goal_loc:
                earliest_goal_timestep = max(earliest_goal_timestep, timestep)
    max_constraint_timestep = max(constraint_table.keys(), default=0)
    max_time = max(max_constraint_timestep, len(my_map) * len(my_map[0]))
    h_value = h_values[start_loc]
    root = {'loc': start_loc, 'g_val': 0, 'h_val': h_value, 'parent': None, 'timestep': 0}
    push_node(open_list, root)
    closed_list[(root['loc'], root['timestep'])] = root
    while len(open_list) > 0:
        curr = pop_node(open_list)
        #############################
        # Task 2.2: Adjust the goal test condition to handle goal constraints
        if curr['loc'] == goal_loc and curr['timestep'] >= earliest_goal_timestep:
            return get_path(curr)
        for dir in range(5):
            if dir < 4:
                child_loc = move(curr['loc'], dir)
            else:
                child_loc = curr['loc']
            if curr['timestep'] + 1 > max_time:
                continue
            if not in_map(my_map, child_loc) or my_map[child_loc[0]][child_loc[1]]:
                continue
            if is_constrained(curr['loc'], child_loc, curr['timestep'] + 1, constraint_table):
                continue
            child = {'loc': child_loc,
                     'g_val': curr['g_val'] + 1,
                     'h_val': h_values[child_loc],
                     'parent': curr,
                     'timestep': curr['timestep'] + 1}
            if (child['loc'], child['timestep']) in closed_list:
                existing_node = closed_list[(child['loc'], child['timestep'])]
                if compare_nodes(child, existing_node):
                    closed_list[(child['loc'], child['timestep'])] = child
                    push_node(open_list, child)
            else:
                closed_list[(child['loc'], child['timestep'])] = child
                push_node(open_list, child)

    return None  # Failed to find solutions


def joint_state_a_star(my_map, starts, goals, h_values, num_agents):
    """ my_map      - binary obstacle map
        start_loc   - start positions
        goal_loc    - goal positions
        num_agent   - total number of agents in fleet
    """

    open_list = []
    closed_list = dict()
    earliest_goal_timestep = 0
    h_value = 0
    ##############################
    # Task 1.1: Iterate through starts and use list of h_values to calculate total h_value for root node
    for i in range(num_agents):
        h_value += h_values[i][starts[i]]

    root = {'loc': starts, 'g_val': 0, 'h_val': h_value, 'parent': None}
    push_node(open_list, root)
    closed_list[tuple(root['loc'])] = root

    ##############################
    # Task 1.1:  Generate set of all possible motions in joint state space
    directions = generate_motions_recursive(num_agents, 0)
    while len(open_list) > 0:
        curr = pop_node(open_list)

        if curr['loc'] == goals:
            return get_path(curr)

        for dir in directions:

            ##############################
            # Task 1.1:  Update position of each agent
            child_loc = move_joint_state(curr['loc'], dir)

            if not all_in_map(my_map, child_loc):
                continue
            ##############################
            # Task 1.1:  Check if any agent is in an obstacle
            valid_move = True
            for loc in child_loc:
                if my_map[loc[0]][loc[1]]:
                    valid_move = False
                    break

            if not valid_move:
                continue

            ##############################
            # Task 1.1:   check for collisions
            if not is_valid_motion(curr['loc'], child_loc):
                continue

            ##############################
            # Task 1.1:  Calculate heuristic value
            h_value = 0
            for i in range(num_agents):
                h_value += h_values[i][child_loc[i]]

            # Create child node
            child = {'loc': child_loc,
                     'g_val': curr['g_val'] + num_agents,
                     'h_val': h_value,
                     'parent': curr}
            if tuple(child['loc']) in closed_list:
                existing_node = closed_list[tuple(child['loc'])]
                if compare_nodes(child, existing_node):
                    closed_list[tuple(child['loc'])] = child
                    push_node(open_list, child)
            else:
                closed_list[tuple(child['loc'])] = child
                push_node(open_list, child)

    return None  # Failed to find solutions
