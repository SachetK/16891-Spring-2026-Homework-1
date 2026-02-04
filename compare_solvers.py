import contextlib
import io
import time
from pathlib import Path

from prioritized import PrioritizedPlanningSolver
from cbs import CBSSolver
from pbs import PBSSolver
import single_agent_planner as sap


def import_mapf_instance(filename):
    f = Path(filename)
    if not f.is_file():
        raise FileNotFoundError(f"{filename} does not exist.")
    with f.open("r") as handle:
        line = handle.readline()
        rows, columns = [int(x) for x in line.split(" ")]
        my_map = []
        for _ in range(rows):
            line = handle.readline()
            my_map.append([])
            for cell in line:
                if cell == "@":
                    my_map[-1].append(True)
                elif cell == ".":
                    my_map[-1].append(False)
        num_agents = int(handle.readline())
        starts = []
        goals = []
        for _ in range(num_agents):
            line = handle.readline()
            sx, sy, gx, gy = [int(x) for x in line.split(" ")]
            starts.append((sx, sy))
            goals.append((gx, gy))
    return my_map, starts, goals


def run_solver(solver_name, solver_cls, my_map, starts, goals, call_limit):
    sap.reset_a_star_call_counter(call_limit)
    start = time.time()
    try:
        solver = solver_cls(my_map, starts, goals)
        with contextlib.redirect_stdout(io.StringIO()):
            paths = solver.find_solution()
        elapsed = time.time() - start
        if paths is None:
            return {
                "solver": solver_name,
                "status": "failed (No solutions)",
                "time_s": elapsed,
                "cost": None,
                "a_star_calls": sap.A_STAR_CALLS,
            }
        return {
            "solver": solver_name,
            "status": "ok",
            "time_s": elapsed,
            "cost": sap.get_sum_of_cost(paths),
            "a_star_calls": sap.A_STAR_CALLS,
        }
    except BaseException as exc:
        elapsed = time.time() - start
        return {
            "solver": solver_name,
            "status": f"failed ({exc})",
            "time_s": elapsed,
            "cost": None,
            "a_star_calls": sap.A_STAR_CALLS,
        }


def run_instance(instance_path, call_limit=500):
    my_map, starts, goals = import_mapf_instance(instance_path)
    results = []
    results.append(run_solver("Prioritized", PrioritizedPlanningSolver, my_map, starts, goals, call_limit))
    results.append(run_solver("CBS", CBSSolver, my_map, starts, goals, call_limit))
    results.append(run_solver("PBS", PBSSolver, my_map, starts, goals, call_limit))
    return results


def main():
    root = Path(__file__).resolve().parent
    instances = [
        root / "instances" / "maze_map.txt",
        root / "instances" / "random_map.txt",
    ]

    for instance_path in instances:
        print(f"Instance: {instance_path}")
        results = run_instance(str(instance_path))
        for row in results:
            cost_str = "None" if row["cost"] is None else str(row["cost"])
            print(
                f"  {row['solver']}: status={row['status']}, "
                f"time_s={row['time_s']:.2f}, cost={cost_str}, "
                f"a_star_calls={row['a_star_calls']}"
            )
        print()


if __name__ == "__main__":
    main()
