import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


FIRST_ROUND_MATCHUPS = [
    (1, 16),
    (8, 9),
    (5, 12),
    (4, 13),
    (6, 11),
    (3, 14),
    (7, 10),
    (2, 15),
]

FORCE_NO_1_16_UPSETS = True
FORCE_NO_2_15_UPSETS = True


@dataclass(frozen=True)
class TeamSeed:
    region: str
    seed: int
    team: str


def normalize_team_name(name: str) -> str:
    return (
        name.replace("St.", "State")
        .replace("St ", "State ")
        .replace(" (Fla.)", " (FL)")
        .strip()
    )


def load_scores(path: str = "march_success_ranking.csv") -> Dict[str, float]:
    df = pd.read_csv(path)
    out: Dict[str, float] = {}
    for t, s in zip(df["team"], df["march_success_score"]):
        score = float(s) if pd.notna(s) else -1e9
        out[normalize_team_name(t)] = score
    return out


def load_bracket(path: str = "bracket_2026.csv") -> List[TeamSeed]:
    rows: List[TeamSeed] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                TeamSeed(
                    region=r["region"].strip(),
                    seed=int(r["seed"]),
                    team=r["team"].strip(),
                )
            )
    return rows


def resolve_play_in(team_field: str, scores: Dict[str, float]) -> str:
    """
    Resolve entries like "Texas / NC State" by picking the higher-scored team.
    If a team is missing from scores, treat its score as very low.
    """
    if "/" not in team_field:
        return team_field
    parts = [p.strip() for p in team_field.split("/") if p.strip()]
    best_team = None
    best_score = -1e9
    for p in parts:
        s = scores.get(normalize_team_name(p), -1e9)
        if s > best_score:
            best_score = s
            best_team = p
    return best_team or parts[0]


def pick_winner(a: str, b: str, scores: Dict[str, float]) -> str:
    sa = scores.get(normalize_team_name(a), -1e9)
    sb = scores.get(normalize_team_name(b), -1e9)
    return a if sa >= sb else b


def build_region_seed_map(rows: List[TeamSeed], scores: Dict[str, float]) -> Dict[Tuple[str, int], str]:
    mapping: Dict[Tuple[str, int], str] = {}
    for r in rows:
        if r.region == "First Four":
            continue
        team = resolve_play_in(r.team, scores)
        mapping[(r.region, r.seed)] = team
    return mapping


def simulate_region(region: str, seed_map: Dict[Tuple[str, int], str], scores: Dict[str, float]) -> Dict[str, List[str]]:
    """
    Returns winners by round for a region:
      round_of_64, round_of_32, sweet_16, elite_8 (regional champ)
    """
    def team(seed: int) -> str:
        return seed_map[(region, seed)]

    r64: List[str] = []
    for a_seed, b_seed in FIRST_ROUND_MATCHUPS:
        a_team = team(a_seed)
        b_team = team(b_seed)

        # Hard constraints: no 1/16 or 2/15 upsets
        if FORCE_NO_1_16_UPSETS and {a_seed, b_seed} == {1, 16}:
            r64.append(a_team if a_seed == 1 else b_team)
            continue
        if FORCE_NO_2_15_UPSETS and {a_seed, b_seed} == {2, 15}:
            r64.append(a_team if a_seed == 2 else b_team)
            continue

        r64.append(pick_winner(a_team, b_team, scores))

    # pairwise
    def next_round(prev: List[str]) -> List[str]:
        return [pick_winner(prev[i], prev[i + 1], scores) for i in range(0, len(prev), 2)]

    r32 = next_round(r64)
    s16 = next_round(r32)
    e8 = next_round(s16)

    return {
        "round_of_64": r64,
        "round_of_32": r32,
        "sweet_16": s16,
        "elite_8": e8,
    }


def print_full_bracket() -> None:
    if not Path("march_success_ranking.csv").exists():
        raise SystemExit("Missing march_success_ranking.csv. Run: python march_success_score.py")

    scores = load_scores("march_success_ranking.csv")
    bracket_rows = load_bracket("bracket_2026.csv")
    seed_map = build_region_seed_map(bracket_rows, scores)

    regions = ["East", "South", "West", "Midwest"]
    region_results = {r: simulate_region(r, seed_map, scores) for r in regions}

    for r in regions:
        print(f"\n{r.upper()}")
        print("Round of 64 winners:")
        for w in region_results[r]["round_of_64"]:
            print(f" - {w}")
        print("Round of 32 winners:")
        for w in region_results[r]["round_of_32"]:
            print(f" - {w}")
        print("Sweet 16 winners:")
        for w in region_results[r]["sweet_16"]:
            print(f" - {w}")
        print("Elite 8 (regional champion):")
        print(f" - {region_results[r]['elite_8'][0]}")

    # Final Four
    east_champ = region_results["East"]["elite_8"][0]
    south_champ = region_results["South"]["elite_8"][0]
    west_champ = region_results["West"]["elite_8"][0]
    midwest_champ = region_results["Midwest"]["elite_8"][0]

    semifinal_1 = pick_winner(east_champ, south_champ, scores)
    semifinal_2 = pick_winner(west_champ, midwest_champ, scores)
    champion = pick_winner(semifinal_1, semifinal_2, scores)

    print("\nFINAL FOUR")
    print(f"East champion: {east_champ}")
    print(f"South champion: {south_champ}")
    print(f"West champion: {west_champ}")
    print(f"Midwest champion: {midwest_champ}")
    print(f"Semifinal (East vs South): {semifinal_1}")
    print(f"Semifinal (West vs Midwest): {semifinal_2}")
    print(f"NATIONAL CHAMPION: {champion}")


def main() -> None:
    if not Path("march_success_ranking.csv").exists():
        raise SystemExit("Missing march_success_ranking.csv. Run: python march_success_score.py")

    scores = load_scores("march_success_ranking.csv")
    bracket_rows = load_bracket("bracket_2026.csv")
    seed_map = build_region_seed_map(bracket_rows, scores)

    regions = ["East", "South", "West", "Midwest"]
    region_results = {r: simulate_region(r, seed_map, scores) for r in regions}

    # Final Four
    east_champ = region_results["East"]["elite_8"][0]
    south_champ = region_results["South"]["elite_8"][0]
    west_champ = region_results["West"]["elite_8"][0]
    midwest_champ = region_results["Midwest"]["elite_8"][0]

    semifinal_1 = pick_winner(east_champ, south_champ, scores)
    semifinal_2 = pick_winner(west_champ, midwest_champ, scores)
    champion = pick_winner(semifinal_1, semifinal_2, scores)

    # Write a simple output CSV of key results
    out_path = "bracket_picks.csv"
    out_rows = [
        {"stage": "East champion", "pick": east_champ},
        {"stage": "South champion", "pick": south_champ},
        {"stage": "West champion", "pick": west_champ},
        {"stage": "Midwest champion", "pick": midwest_champ},
        {"stage": "Final Four (East vs South)", "pick": semifinal_1},
        {"stage": "Final Four (West vs Midwest)", "pick": semifinal_2},
        {"stage": "National Champion", "pick": champion},
    ]
    pd.DataFrame(out_rows).to_csv(out_path, index=False)

    print("Regional champions:")
    print(f"  East: {east_champ}")
    print(f"  South: {south_champ}")
    print(f"  West: {west_champ}")
    print(f"  Midwest: {midwest_champ}")
    print("\nFinal Four picks:")
    print(f"  East vs South -> {semifinal_1}")
    print(f"  West vs Midwest -> {semifinal_2}")
    print(f"\nNational Champion: {champion}")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()

