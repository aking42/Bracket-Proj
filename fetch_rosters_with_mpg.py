import json
import os
from typing import Any, Dict, List

import cbbd
import pandas as pd


def build_rosters_with_mpg(season: int = 2025) -> None:
    """
    Fetch team rosters and player season stats from the cbbd API and
    create a CSV file with minutes-weighted roster information.

    Output: rosters_with_mpg.csv with at least:
        team, player, yr, mpg, player_id, minutes, games
    """
    configuration = cbbd.Configuration(
        host="https://api.collegebasketballdata.com",
        access_token=os.environ.get("BEARER_TOKEN", ""),
    )

    if not configuration.access_token:
        raise RuntimeError(
            'BEARER_TOKEN environment variable is not set. '
            'In bash, run: export BEARER_TOKEN="YOUR_API_TOKEN_HERE"'
        )

    with cbbd.ApiClient(configuration) as api_client:
        teams_api = cbbd.TeamsApi(api_client)
        stats_api = cbbd.StatsApi(api_client)

        # --- 1) Get roster with class/year per player ---
        roster_resp = teams_api.get_team_roster(season=season)

        # Debug: dump the first team object so we can inspect actual keys
        if roster_resp:
            with open("debug_team_roster_sample.json", "w", encoding="utf-8") as f:
                json.dump(roster_resp[0].to_dict(), f, indent=2)

        # Build roster rows, deriving class/yr from startSeason relative to target season
        roster_rows: List[Dict[str, Any]] = []
        for team in roster_resp:
            t = team.to_dict()
            team_name = t.get("team", "")
            for p in t.get("players", []):
                first = p.get("firstName") or p.get("first_name", "") or ""
                last = p.get("lastName") or p.get("last_name", "") or ""
                name = f"{first} {last}".strip()

                start_season = p.get("startSeason")
                # Derive years in program; fallback to 1 if missing
                if start_season:
                    years = max(1, min(5, season - int(start_season) + 1))
                else:
                    years = 1

                # Map years to class label
                label_map = {1: "Fr", 2: "So", 3: "Jr", 4: "Sr", 5: "Gr"}
                yr_label = label_map.get(years, "Fr")

                roster_rows.append(
                    {
                        "team": team_name,
                        "player": name,
                        "yr": yr_label,
                        "yr_points": years,
                    }
                )

        df_roster = pd.DataFrame(roster_rows)

        # --- 2) Get player season stats with minutes & games ---
        ps_resp = stats_api.get_player_season_stats(season=season)

        # Debug: dump the first player stats object so we can inspect keys
        if ps_resp:
            with open("debug_player_stats_sample.json", "w", encoding="utf-8") as f:
                json.dump(ps_resp[0].to_dict(), f, indent=2)

        stat_rows: List[Dict[str, Any]] = []
        for ps in ps_resp:
            d = ps.to_dict()
            team_name = d.get("team", "")
            name = d.get("name", "")
            stats = d.get("stats") or d
            minutes = (
                stats.get("minutes")
                or stats.get("totalMinutes")
                or stats.get("total_minutes")
            )
            games = stats.get("games") or stats.get("gamesPlayed") or stats.get("games_played")
            if not name or minutes is None or games in (None, 0):
                continue
            mpg = minutes / games
            stat_rows.append(
                {
                    "team": team_name,
                    "player": name,
                    "minutes": minutes,
                    "games": games,
                    "mpg": mpg,
                }
            )

        df_stats = pd.DataFrame(stat_rows)

    # --- 3) Join roster + stats and write rosters_with_mpg.csv ---
    if df_stats.empty:
        # Fallback: write roster only (no MPG available from stats API)
        df = df_roster.copy()
        df["minutes"] = None
        df["games"] = None
        df["mpg"] = 0.0
        print(
            "Warning: player season stats response was empty; "
            "writing roster without real MPG (mpg set to 0)."
        )
    else:
        # Join by team + player name
        df = df_roster.merge(df_stats, on=["team", "player"], how="left")

    # Keep most relevant columns first
    cols_order = ["team", "player", "yr", "mpg", "minutes", "games"]
    for c in cols_order:
        if c not in df.columns:
            df[c] = None
    df = df[cols_order + [c for c in df.columns if c not in cols_order]]

    df.to_csv("rosters_with_mpg.csv", index=False)
    print("Wrote rosters_with_mpg.csv with columns:", ", ".join(cols_order))


if __name__ == "__main__":
    build_rosters_with_mpg()

