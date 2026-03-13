import os

import cbbd
import pandas as pd


def main() -> None:
    cfg = cbbd.Configuration(
        host="https://api.collegebasketballdata.com",
        access_token=os.environ.get("BEARER_TOKEN", ""),
    )
    if not cfg.access_token:
        raise RuntimeError(
            'BEARER_TOKEN environment variable is not set. '
            'In bash, run: export BEARER_TOKEN="YOUR_API_TOKEN_HERE"'
        )

    with cbbd.ApiClient(cfg) as api_client:
        stats_api = cbbd.StatsApi(api_client)
        ps = stats_api.get_player_season_stats(season=2025)

    rows = [p.to_dict() for p in ps]
    print("num player season records:", len(rows))

    df = pd.DataFrame(rows)
    df.to_csv("debug_player_stats_full.csv", index=False)
    print("Wrote debug_player_stats_full.csv for inspection.")


if __name__ == "__main__":
    main()

