import csv
from collections import defaultdict
from pathlib import Path


def load_costs(csv_path: Path) -> dict[str, list[int]]:
    costs = defaultdict(list)
    with csv_path.open(newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row:
                continue
            if len(row) < 2:
                raise ValueError(f"Malformed row in {csv_path}: {row}")
            key = row[0].strip()
            cost = int(row[1])
            costs[key].append(cost)
    return costs


def main() -> int:
    root = Path(__file__).resolve().parent
    results_path = root / "results.csv"
    expected_path = root / "instances" / "min-sum-of-costs.csv"

    results = load_costs(results_path)
    expected = load_costs(expected_path)

    results_keys = set(results.keys())
    expected_keys = set(expected.keys())

    missing_in_results = sorted(expected_keys - results_keys)
    missing_in_expected = sorted(results_keys - expected_keys)

    mismatches = []
    for key in sorted(results_keys & expected_keys):
        if results[key] > expected[key]:
            mismatches.append((key, expected[key], results[key]))

    if missing_in_results:
        print("Missing in results.csv:")
        for key in missing_in_results:
            print(f"  {key}")

    if missing_in_expected:
        print("Missing in min-sum-of-costs.csv:")
        for key in missing_in_expected:
            print(f"  {key}")

    if mismatches:
        print("Mismatched costs:")
        for key, exp, got in mismatches:
            print(f"  {key}: expected {exp}, got {got}")

    if not missing_in_results and not missing_in_expected and not mismatches:
        print("All costs match.")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
