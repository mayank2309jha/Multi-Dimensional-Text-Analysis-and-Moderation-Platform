"""Entry point for the toxicity-detection baseline pipeline (Stage 1 + Stage 2).

Usage:
    python main.py
    python main.py --data-path data/combined_data.csv --sample-per-class 20000
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.model_selection import train_test_split

from configs import config
from src.data.load import balanced_sample, clean, encode_labels, load_raw_data
from src.data.preprocess import preprocess_dataframe
from src.evaluation.metrics import (
    cross_validate,
    evaluate,
    majority_baseline,
    results_table,
    save_results,
)
from src.features.vectorizers import build_tfidf
from src.models.classical import build_models, train_and_time, tune_multinomial_nb
from deployment.model_io import save_model_bundle


def run_baselines(
    data_path=None,
    sample_per_class: int = config.SAMPLES_PER_CLASS,
    tfidf_features: int = config.TFIDF_MAX_FEATURES,
    save_model: bool = True,
):
    print(f"Loading raw data from {data_path or config.RAW_DATA_PATH} ...")
    df = load_raw_data(data_path)
    df = clean(df)
    df = balanced_sample(df, sample_per_class)
    df = encode_labels(df)
    print(f"Working set: {len(df)} rows ({sample_per_class}/class requested)")

    print("Preprocessing text ...")
    df = preprocess_dataframe(df)

    train_df, test_df = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=df[config.LABEL_COLUMN],
    )

    print("Fitting TF-IDF on train only ...")
    vectorizer, X_train, X_test = build_tfidf(
        train_df[config.TEXT_COLUMN], test_df[config.TEXT_COLUMN], tfidf_features
    )
    y_train, y_test = train_df[config.LABEL_COLUMN], test_df[config.LABEL_COLUMN]

    rows = [majority_baseline(y_train, y_test)]
    fitted_models = {}

    print("Tuning MultinomialNB (alpha in a sane range, not 1.5M-2M) ...")
    nb_model, nb_params = tune_multinomial_nb(X_train, y_train)
    print(f"  best params: {nb_params}")
    nb_model, y_pred, tt, pt = train_and_time(nb_model, X_train, y_train, X_test)
    cv = cross_validate(nb_model, X_train, y_train)
    rows.append(evaluate("multinomial_nb", y_test, y_pred, tt, pt, cv))
    fitted_models["multinomial_nb"] = nb_model

    for name, model in build_models().items():
        print(f"Training {name} ...")
        model, y_pred, tt, pt = train_and_time(model, X_train, y_train, X_test)
        cv = cross_validate(model, X_train, y_train)
        rows.append(evaluate(name, y_test, y_pred, tt, pt, cv))
        fitted_models[name] = model

    table = results_table(rows)
    path = save_results(table)
    print(f"\nResults saved to {path}\n")
    print(table.to_string(index=False))

    if save_model:
        best_name = table[table["model"] != "majority_baseline"].iloc[0]["model"]
        bundle_path = save_model_bundle(fitted_models[best_name], vectorizer, best_name)
        print(f"\nBest model ({best_name}) + vectorizer saved to {bundle_path}")

    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Toxicity-detection baseline pipeline")
    parser.add_argument("--data-path", type=str, default=None, help="Path to combined_data.csv")
    parser.add_argument("--sample-per-class", type=int, default=config.SAMPLES_PER_CLASS)
    parser.add_argument("--tfidf-features", type=int, default=config.TFIDF_MAX_FEATURES)
    parser.add_argument("--no-save-model", action="store_true", help="Skip saving the best model bundle")
    args = parser.parse_args()

    run_baselines(
        args.data_path, args.sample_per_class, args.tfidf_features, save_model=not args.no_save_model
    )
