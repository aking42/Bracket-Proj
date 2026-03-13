import os
import pandas as pd
import cbbd


def main() -> None:
    configuration = cbbd.Configuration(
        host="https://api.collegebasketballdata.com",
        access_token=os.environ.get("BEARER_TOKEN", ""),
    )

    if not configuration.access_token:
        raise RuntimeError(
            "BEARER_TOKEN environment variable is not set. "
            "In bash, run: export BEARER_TOKEN=\"YOUR_API_TOKEN_HERE\""
        )

    with cbbd.ApiClient(configuration) as api_client:
        stats_api = cbbd.StatsApi(api_client)
        # Adjust the season as needed
        team_stats = stats_api.get_team_season_stats(season=2025)
        df = pd.DataFrame([s.to_dict() for s in team_stats])
        df.to_csv("team_season_stats_2025.csv", index=False)
        print("Wrote team_season_stats_2025.csv")


if __name__ == "__main__":
    main()