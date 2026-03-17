import ast
import os
import numpy as np
import pandas as pd


def zscore(series: pd.Series) -> pd.Series:
    """
    Return a z-scored version of a numeric series.

    Missing values are filled with the column mean so they contribute 0 after z-scoring.
    This prevents NaNs from propagating into the composite score when an API field is
    missing for a team.
    """
    s = pd.to_numeric(series, errors="coerce")
    mean = s.mean(skipna=True)
    std = s.std(ddof=0, skipna=True)
    if std == 0 or np.isnan(std):
        return pd.Series(0.0, index=s.index)
    filled = s.fillna(mean)
    return (filled - mean) / std


def load_minutes_weighted_experience(df_teams: pd.DataFrame) -> pd.Series:
    """
    Compute a minutes-weighted experience score for each team based on a
    separate roster file with MPG and YR.

    Expected roster CSV schema (example columns):
        team, player, yr, mpg

    Where:
        - team: must match the 'team' column in data26.csv
        - yr: class label such as 'Fr', 'So', 'Jr', 'Sr', 'Gr'
        - mpg: minutes per game for that player
    """
    roster_path = "rosters_with_mpg.csv"
    if not os.path.exists(roster_path):
        # If no roster file is present yet, fall back to zeros.
        # This keeps the script runnable; you can later add a real
        # rosters_with_mpg.csv file to get non-zero experience values.
        return pd.Series(0.0, index=df_teams.index)

    roster = pd.read_csv(roster_path)

    # Normalize column names a bit
    col_lower = {c.lower(): c for c in roster.columns}
    team_col = col_lower.get("team", "team")
    yr_col = col_lower.get("yr", "yr")
    mpg_col = col_lower.get("mpg", "mpg")

    # Prefer precomputed yr_points if present; otherwise map labels to points
    if "yr_points" in roster.columns:
        roster["yr_points"] = roster["yr_points"].fillna(0)
    else:
        yr_map = {
            "Fr": 1,
            "So": 2,
            "Jr": 3,
            "Sr": 4,
            "Gr": 5,
            "5th": 5,
        }
        roster["yr_points"] = roster[yr_col].map(yr_map).fillna(0)

    roster["mpg"] = roster[mpg_col].fillna(0)

    # Minutes-weighted average experience per team
    grouped = roster.groupby(team_col).apply(
        lambda g: (
            (g["yr_points"] * g["mpg"]).sum() / g["mpg"].sum()
            if g["mpg"].sum() > 0
            else 0.0
        )
    )

    # Align back to df_teams index using 'team' column
    exp_series = df_teams["team"].map(grouped).fillna(0.0)
    return exp_series


def main() -> None:
    # Prefer the most recent EvanMiya export if present
    csv_candidates = ["3.17data.csv", "data26.csv"]
    csv_path = next((p for p in csv_candidates if os.path.exists(p)), csv_candidates[-1])
    df = pd.read_csv(csv_path)

    # Load team-level API stats (turnovers, rebounding, four-factors) from cbbd
    api_stats_path = "team_season_stats_2025.csv"
    if os.path.exists(api_stats_path):
        df_api_raw = pd.read_csv(api_stats_path)

        # Parse the nested dict-like strings in teamStats and opponentStats
        def parse_stats(s: str) -> dict:
            try:
                return ast.literal_eval(s)
            except (ValueError, SyntaxError):
                return {}

        df_api_raw["teamStats_parsed"] = df_api_raw["teamStats"].apply(parse_stats)
        df_api_raw["opponentStats_parsed"] = df_api_raw["opponentStats"].apply(parse_stats)

        def extract_api_features(row: pd.Series) -> pd.Series:
            tstats = row.get("teamStats_parsed", {}) or {}
            ostats = row.get("opponentStats_parsed", {}) or {}

            # Offensive rebounding %
            off_reb_pct = (
                tstats.get("fourFactors", {}).get("offensiveReboundPct", np.nan)
            )

            # Approximate defensive rebounding % as 100 - opponent ORB%
            opp_off_reb_pct = (
                ostats.get("fourFactors", {}).get("offensiveReboundPct", np.nan)
            )
            def_reb_pct = (
                100.0 - opp_off_reb_pct if not pd.isna(opp_off_reb_pct) else np.nan
            )

            # Turnover ratio (lower is better)
            to_ratio = (
                tstats.get("fourFactors", {}).get("turnoverRatio", np.nan)
            )

            return pd.Series(
                {
                    "off_reb_pct_api": off_reb_pct,
                    "def_reb_pct_api": def_reb_pct,
                    "to_ratio_api": to_ratio,
                }
            )

        df_api_feats = df_api_raw.copy()
        df_api_feats[["off_reb_pct_api", "def_reb_pct_api", "to_ratio_api"]] = df_api_feats.apply(
            extract_api_features, axis=1
        )

        # Keep only team name and the derived features
        df_api = df_api_feats[["team", "off_reb_pct_api", "def_reb_pct_api", "to_ratio_api"]]

        # Merge cbbd features into main DataFrame
        df = df.merge(df_api, on="team", how="left")
    else:
        # If API stats file is missing, create NaN placeholders so z-scoring neutralizes them.
        df["off_reb_pct_api"] = np.nan
        df["def_reb_pct_api"] = np.nan
        df["to_ratio_api"] = np.nan

    # Basic derived features
    df["win_pct"] = df["wins"] / (df["wins"] + df["losses"])
    df["min_obpr_dbpr"] = df[["obpr", "dbpr"]].min(axis=1)

    # Experience: minutes-weighted by MPG from a separate roster file
    df["experience_raw"] = load_minutes_weighted_experience(df)

    # Standardized components (tempo removed from the model as requested)
    z_bpr = zscore(df["bpr"])
    z_balance = zscore(df["min_obpr_dbpr"])
    z_opp_adjust = zscore(df["opponent_adjust"])
    z_runs_margin = zscore(df["runs_margin"])
    z_win_pct = zscore(df["win_pct"])
    z_rank_inj = zscore(df["rank_inj"])  # lower rank_inj is better, so subtract later
    z_experience = zscore(df["experience_raw"])

    # API-based rebounding and turnover metrics
    z_off_reb = zscore(df["off_reb_pct_api"])
    z_def_reb = zscore(df["def_reb_pct_api"])
    z_to_ratio = zscore(df["to_ratio_api"])

    # Composite March Success Score (updated hand-tuned weights):
    # - Heavier on core strength and balance
    # - Includes experience with a modest positive weight
    # - Adds rebounding (positive) and turnover ratio (negative) from cbbd API
    # - No tempo term
    df["march_success_score"] = (
        0.34 * z_bpr
        + 0.14 * z_balance
        + 0.14 * z_opp_adjust
        + 0.09 * z_runs_margin
        + 0.09 * z_win_pct
        + 0.07 * z_experience
        - 0.06 * z_rank_inj
        + 0.05 * z_off_reb
        + 0.04 * z_def_reb
        - 0.06 * z_to_ratio
    )

    cols_to_show = [
        "rank",
        "team",
        "bpr",
        "obpr",
        "dbpr",
        "opponent_adjust",
        "runs_margin",
        "win_pct",
        "off_reb_pct_api",
        "def_reb_pct_api",
        "to_ratio_api",
        "experience_raw",
        "rank_inj",
        "march_success_score",
    ]

    top = df.sort_values("march_success_score", ascending=False)[cols_to_show].reset_index(drop=True)

    # Print top 25 teams with a compact table
    header = "Top 25 teams by March Success Score:\n"
    with pd.option_context("display.max_rows", 25, "display.max_columns", None):
        table_str = top.head(25).to_string(index=False, justify="left", col_space=10)

    print(header)
    print(table_str)

    # Also write full ranking to a text file
    output_txt_path = "march_success_ranking.txt"
    with open(output_txt_path, "w", encoding="utf-8") as f:
        f.write("Full ranking by March Success Score (all teams):\n\n")
        with pd.option_context("display.max_rows", None, "display.max_columns", None):
            full_table_str = top.to_string(index=False, justify="left", col_space=10)
        f.write(full_table_str)
        f.write("\n")

    # And write a pure CSV version for Excel / other tools
    output_csv_path = "march_success_ranking.csv"
    top.to_csv(output_csv_path, index=False)

    print(f"\nInput EvanMiya file: {csv_path}")
    print(f"Wrote full ranking to {output_txt_path} and {output_csv_path}")


if __name__ == "__main__":
    main()


