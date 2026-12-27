"""cli tool to train an nfl expected points model"""

from argparse import ArgumentParser

import pandas as pd
from flaml import AutoML


def _process_cmd_line():
    parser = ArgumentParser(description="Train an NFL expected points model")
    parser.add_argument("training_data_file", help="file containing training data")
    parser.add_argument("model_file", help="name of file to save model to")
    fit_group = parser.add_mutually_exclusive_group()
    fit_group.add_argument(
        "--fit_time", metavar="SECS", type=int, help="default is --fit_max_iter set to 2"
    )
    fit_group.add_argument(
        "--fit_max_iter", metavar="iterations", type=int, help="default is to set this to 2"
    )

    args = parser.parse_args()
    if args.fit_time:
        fit_args = {"time_budget": args.fit_time}
    else:
        fit_args = {"max_iter": args.fit_max_iter or 2}

    if args.training_data_file.endswith((".pq", ".parquet")):
        return args.model_file, pd.read_parquet(args.training_data_file), fit_args
    if args.training_data_file.endswith(".csv"):
        return args.model_file, pd.read_csv(args.training_data_file), fit_args
    parser.error(
        f"Don't know how to load file of type/extension '.{args.training_data_file.rsplit('.', 1)[-1]}'"
    )


def _fit(df: pd.DataFrame, fit_args: dict):
    X_train = df.drop(columns=["category"])
    automl = AutoML()
    automl.fit(
        X_train=X_train,
        y_train=df.category,
        metric="log_loss",
        eval_method="holdout",
        allow_label_overlap=False,
        task="multiclass",
        early_stop=True,  # stop sooner if converged
        seed=0,
        **fit_args,
    )
    print(automl.best_estimator, automl.best_config)
    print("validation log loss:", automl.best_loss)
    return automl


def _save(filename, model):
    print(f"Saving model to '{filename}'")
    model.pickle(filename)


if __name__ == "__main__":
    out_filename, training_df, fit_args = _process_cmd_line()
    model = _fit(training_df, fit_args)
    _save(out_filename, model)
