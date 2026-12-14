#!/usr/bin/env python
"""script to transform play by play export data to EP training data"""

from argparse import ArgumentParser

import pandas as pd
from fantasy_py import InvalidArgumentsException


def _create_feature_rows(
    game_pbp_df,
    from_play_num: int,
    to_play_num: int | None = None,
    scoring_play_row: None | pd.Series = None,
):
    """create feature data for pbp play rows with game numbers from_play_num (inclusive)
    to to_play_num (inclusive) if no score should be applied, or to the scoring_play_row (exclusive) with
    a score category based on the scoring play"""
    if scoring_play_row is None:
        assert to_play_num is None
        last_play_num = to_play_num
        cat_post_fix = "NO-SCORE"
    else:
        last_play_num = scoring_play_row.play_number - 1
        if scoring_play_row["outcome:touchdown"]:
            cat_post_fix = "TD"
        elif scoring_play_row["outcome:field-goal"]:
            cat_post_fix = "FG"
        elif scoring_play_row["outcome:safety"]:
            cat_post_fix = "SAFETY"
        else:
            raise InvalidArgumentsException("scoring play row is not a field goal, td or safety")

    def _features(game_row: pd.Series):
        if scoring_play_row is None:
            category = "NO-SCORE"
        elif scoring_play_row.team != game_row.team:
            category = "OPP-" + cat_post_fix
        else:
            category = cat_post_fix
        fld_pos_team, fld_pos_yrd_str = (
            game_row.fld_pos.split("-") if game_row.fld_pos != "50" else (None, 50)
        )
        fld_pos_yrd = int(fld_pos_yrd_str)
        if fld_pos_yrd == 50:
            goal_to_go = False
            yards_to_goal = 50
        elif game_row.team != fld_pos_team:
            goal_to_go = fld_pos_yrd == game_row.yrds_to_go
            yards_to_goal = fld_pos_yrd
        else:
            goal_to_go = False
            yards_to_goal = 100 - fld_pos_yrd

        secs_left = game_row.time_remaining
        assert game_row.period <= 4
        if game_row.period in (1, 3):
            secs_left += 60 * 15
        team_score = game_row.home_score - game_row.away_score
        if game_row.team == game_row.away:
            team_score *= -1
        row = {
            "category": category,
            "down": game_row.down,
            "yards-to-go": game_row.yrds_to_go,
            "goal-to-go": goal_to_go,
            "yards-to-goal": yards_to_goal,
            "secs_left_in_half": secs_left,
            "score_diff": team_score,
        }
        raise NotImplementedError("""
- timeouts for each team
- wind speed
        """)
        return row

    feature_rows_df = game_pbp_df.query("@from_play_num <= play_number <= @last_play_num").apply(
        _features, axis=1, result_type="expand"
    )
    return feature_rows_df


def _process_cmd_line():
    parser = ArgumentParser(
        description="Transform data play by play export data to Expected Points model training data"
    )
    parser.add_argument("pbp_export_file", help="file to load pbp data from")
    parser.add_argument("output_xformed_file", help="file to write transformed data to")
    args = parser.parse_args()

    if not args.output_xformed_file.endswith((".pq", ".parquet", ".csv")):
        parser.error(
            f"Don't know how to save to a file with type/extension '.{args.output_xformed_file.rsplit('.', 1)[-1]}'"
        )

    if args.pbp_export_file.endswith((".pq", ".parquet")):
        pbp_df = pd.read_parquet(args.pbp_export_file)
    elif args.pbp_export_file.endswith(".csv"):
        pbp_df = pd.read_csv(args.pbp_export_file)
    else:
        parser.error(
            f"Don't know how to load file of type/extension '.{args.pbp_export_file.rsplit('.', 1)[-1]}'"
        )

    xformed_dfs: list[pd.DataFrame] = []
    for season in pbp_df.season.unique():
        season_df = pbp_df[pbp_df.season == season]
        for week in season_df.game_number.unique():
            week_df = season_df[season_df.game_number == week]
            for home in week_df.home.unique():
                # drop all non-down and yardage plays and all overtime plays
                game_pbp_df = (
                    week_df[(week_df.home == home) & (week_df.period < 5)]
                    .sort_values("play_number")
                    .query("down.notna()")
                )

                first_half = True
                start_play_number = 1
                end_of_first_half_play_num = game_pbp_df.query("period == 3").iloc[0].play_number

                # iterate through scoring plays (tds, fgs, safeties)
                # TODO: perhaps here or earlier use play number as index?
                for _, scoring_play in game_pbp_df[
                    game_pbp_df["outcome:safety"]
                    | game_pbp_df["outcome:touchdown"]
                    | ((game_pbp_df["type"] == "field-goal") & game_pbp_df["outcome:fg/xp-made"])
                ].iterrows():
                    # all non-down, non-scoring plays prior to this play in the same have gets a category based on this scoring play
                    if first_half and scoring_play.period > 2:
                        # still processing first half plays but the next scoring play is in the second half
                        if (
                            feature_rows_df := _create_feature_rows(
                                game_pbp_df,
                                start_play_number,
                                to_play_num=end_of_first_half_play_num,
                            )
                        ) is not None:
                            xformed_dfs.append(feature_rows_df)
                        first_half = False
                        start_play_number = end_of_first_half_play_num + 1

                    if (
                        feature_rows_df := _create_feature_rows(
                            game_pbp_df, start_play_number, scoring_play_row=scoring_play
                        )
                    ) is not None:
                        xformed_dfs.append(feature_rows_df)
                    start_play_number = scoring_play.play_number + 1

                # handle end of regulation play
                end_of_reg_play_num = (
                    game_pbp_df.iloc[-1].play_number
                    if game_pbp_df.period.iloc[-1] == 4
                    else game_pbp_df.query("period == 4").play_number.iloc[-1]
                )
                if (
                    feature_rows_df := _create_feature_rows(
                        game_pbp_df, start_play_number, to_play_num=end_of_reg_play_num + 1
                    )
                ) is not None:
                    xformed_dfs.append(feature_rows_df)

    xformed_df = pd.concat(xformed_dfs)
    if args.output_xformed_file.endswith((".pq", ".parquet")):
        xformed_df.to_parquet(args.output_xformed_file)
    else:
        assert args.output_xformed_file.endswith(".csv")
        xformed_df.to_csv(args.output_xformed_file, index=False)


if __name__ == "__main__":
    _process_cmd_line()
