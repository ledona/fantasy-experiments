#!/usr/bin/env python
"""script to transform NFL play by play export data to expected points training data"""

from argparse import ArgumentParser
from typing import cast

import pandas as pd
from fantasy_py import InvalidArgumentsException, db, log
from fantasy_py.sport import NFLDatabaseManager
from fantasy_py.sport.extra_stats import WeatherStation
from fantasy_py.sport.game_stats import GameWeatherDict
from sqlalchemy.orm import Session
from tqdm import tqdm

_LOGGER = log.get_logger(__name__)


def _create_feature_rows(
    game_pbp_df: pd.DataFrame,
    from_play_num: int,
    weather: GameWeatherDict,
    to_play_num: int | None = None,
    scoring_play_row: None | pd.Series = None,
    scoring_team: str | None = None,
) -> pd.DataFrame | None:
    """create feature data for pbp play rows with game numbers from_play_num (inclusive)
    to to_play_num (inclusive) if no score should be applied, or to the scoring_play_row (inclusive) with
    a score category based on the scoring play and scoring_team"""
    assert (scoring_play_row is None) == (scoring_team is None)
    if scoring_play_row is None:
        assert to_play_num is not None, (
            "is scoring play is none then we should be processing "
            "to enf of half, to_play_num should be the end of half play"
        )
        last_play_num = to_play_num
        cat_post_fix = "NO-SCORE"
    else:
        last_play_num = scoring_play_row.play_number
        if scoring_play_row["outcome:touchdown"]:
            cat_post_fix = "TD"
        elif scoring_play_row["outcome:fg/xp-made"]:
            cat_post_fix = "FG"
        elif scoring_play_row["outcome:safety"]:
            cat_post_fix = "SAFETY"
        else:
            raise InvalidArgumentsException("scoring play row is not a field goal, td or safety")

    def _features(game_row: pd.Series):
        if scoring_play_row is None:
            category = "NO-SCORE"
        elif scoring_team != game_row.team:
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
        score_diff = game_row.home_score - game_row.away_score
        team_ha, opp_team_ha = (
            ("away", "home") if game_row.team == game_row.away else ("home", "away")
        )
        if team_ha == "away":
            score_diff *= -1
        row = {
            "category": category,
            "down": game_row.down,
            "yards-to-go": game_row.yrds_to_go,
            "goal-to-go": goal_to_go,
            "yards-to-goal": yards_to_goal,
            "secs-left-in-half": secs_left,
            "score_diff": score_diff,
            "timeouts-left-in-half": game_row[team_ha + "_timeouts_left_in_half"],
            "opp_timeouts-left-in-half": game_row[opp_team_ha + "_timeouts_left_in_half"],
            "wind": 0 if weather["indoors"] else weather["wind_vel"],
        }
        return row

    feature_rows_df = game_pbp_df.query("@from_play_num <= play_number <= @last_play_num").apply(
        _features, axis=1, result_type="expand"
    )
    if feature_rows_df.empty:
        return None
    assert len(feature_rows_df.columns) < 20
    return feature_rows_df


def _scoring_team(game_all_df: pd.DataFrame, scoring_play: pd.Series, game: db.Game) -> str:
    """team whose score increases after the scoring play (row scores are pre-play)"""
    next_rows_df = game_all_df[game_all_df.play_number > scoring_play.play_number]
    if next_rows_df.empty:
        # scoring play is the game's last play, use the final score
        post_scores = {"home": game.score_home, "away": game.score_away}
    else:
        next_row = next_rows_df.iloc[0]
        post_scores = {ha: next_row[ha + "_score"] for ha in ("home", "away")}
    deltas = {ha: post_scores[ha] - scoring_play[ha + "_score"] for ha in ("home", "away")}
    scored = [ha for ha, delta in deltas.items() if delta > 0]
    if len(scored) == 1:
        return scoring_play[scored[0]]

    _LOGGER.warning(
        "%s-%s %s@%s play %s: %s teams scored %s, inferring scoring team from play outcome",
        scoring_play.season,
        scoring_play.game_number,
        scoring_play.away,
        scoring_play.home,
        scoring_play.play_number,
        len(scored),
        deltas,
    )
    # td delta may include the try when post_scores come from a later play or the final score
    if scoring_play["outcome:touchdown"]:
        expected_deltas = {6, 7, 8}
    elif scoring_play["outcome:fg/xp-made"]:
        expected_deltas = {3}
    elif scoring_play["outcome:safety"]:
        expected_deltas = {2}
    else:
        raise InvalidArgumentsException("scoring play row is not a field goal, td or safety")
    matches = [ha for ha, delta in deltas.items() if delta in expected_deltas]
    assert len(matches) == 1, (
        f"unable to infer scoring team {scoring_play.play_number=} {deltas=} {expected_deltas=}"
    )
    return scoring_play[matches[0]]


def _get_xformed_dfs_for_season(season_df: pd.DataFrame, session: Session, season: int):
    xformed_dfs: list[pd.DataFrame] = []
    for week in tqdm(season_df.game_number.unique(), desc="weeks", leave=False):
        epoch = NFLDatabaseManager.epoch_for_game_number(int(season), int(week))
        weather_station = cast(
            WeatherStation,
            WeatherStation.get_weather_station(NFLDatabaseManager, epoch, readonly_weather=True),
        )
        week_df = season_df[season_df.game_number == week]
        for home in tqdm(week_df.home.unique(), desc="games", leave=False):
            game = (
                session.query(db.Game)
                .filter(
                    db.Game.season == season,
                    db.Game.game_number == epoch.game_number,
                    db.Game.home_team_id == db.Team.id,
                    db.Team.abbr == home,
                )
                .one()
            )
            weather = weather_station.get_weather(session, game)

            game_all_df = week_df[week_df.home == home].sort_values("play_number")
            # drop all non-down and yardage plays and all overtime plays
            game_pbp_df = game_all_df[game_all_df.period < 5].query("down.notna()")

            first_half = True
            start_play_number = 1
            end_of_first_half_play_num = game_pbp_df.query("period <= 2").iloc[-1].play_number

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
                            weather,
                            to_play_num=end_of_first_half_play_num,
                        )
                    ) is not None:
                        xformed_dfs.append(feature_rows_df)
                    first_half = False
                    start_play_number = end_of_first_half_play_num + 1

                if (
                    feature_rows_df := _create_feature_rows(
                        game_pbp_df,
                        start_play_number,
                        weather,
                        scoring_play_row=scoring_play,
                        scoring_team=_scoring_team(game_all_df, scoring_play, game),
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
                    game_pbp_df, start_play_number, weather, to_play_num=end_of_reg_play_num + 1
                )
            ) is not None:
                xformed_dfs.append(feature_rows_df)
    return xformed_dfs


def _process_cmd_line():
    parser = ArgumentParser(
        description="Transform data play by play export data to Expected Points model training data"
    )
    parser.add_argument("dbfile", help="sport database file")
    parser.add_argument("pbp_export_file", help="file to load pbp data from")
    parser.add_argument("output_xformed_file", help="file to write transformed data to")

    parser.add_argument("--seasons", metavar="SEASON | SEASON-SEASON")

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

    available_seasons = pbp_df.season.unique()
    if args.seasons is None:
        seasons = available_seasons
    elif "-" not in args.seasons:
        if not args.seasons.isdigit():
            parser.error("--seasons must be an int or string of form SEASON-SEASON")
        season = int(args.seasons)
        if season not in available_seasons:
            parser.error(f"requested season {season} is not available. {available_seasons=}")
        seasons = [season]
    else:
        seasons_split = args.seasons.split("-")
        if (
            len(seasons_split) != 2
            or not seasons_split[0].isdigit()
            or not seasons_split[1].isdigit()
            or (start_season := int(seasons_split[0])) >= (stop_season := int(seasons_split[1]))
        ):
            parser.error(
                "season range is not valid, start season and end season must be ints, "
                "and start_season must be before the end season"
            )
        if start_season not in available_seasons or stop_season not in available_seasons:
            parser.error(
                f"{start_season=} or {stop_season=} are not available. {available_seasons=}"
            )
        seasons = [season for season in available_seasons if start_season <= season <= stop_season]
    db_obj = db.get_db_obj(args.dbfile)

    xformed_dfs: list[pd.DataFrame] = []

    with db_obj.session_scoped() as session:
        for season in tqdm(seasons, desc="seasons"):
            season_df = pbp_df[pbp_df.season == season]
            season_dfs = _get_xformed_dfs_for_season(season_df, session, int(season))
            xformed_dfs.extend(season_dfs)
    xformed_df = pd.concat(xformed_dfs)
    if args.output_xformed_file.endswith((".pq", ".parquet")):
        xformed_df.to_parquet(args.output_xformed_file)
    else:
        assert args.output_xformed_file.endswith(".csv")
        xformed_df.to_csv(args.output_xformed_file, index=False)
    print(f"data written to '{args.output_xformed_file}'")


if __name__ == "__main__":
    log.enable_progress()
    _process_cmd_line()
