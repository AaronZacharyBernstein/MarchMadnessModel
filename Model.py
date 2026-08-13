import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import re

# ==========================================
# 1. PERMANENT CONFIGURATION
# ==========================================
HISTORICAL_FILE = 'March Madness data - Sheet1.csv'
FIELD_2026_FILE = '2026_Tournament_Field - Sheet1.csv'
TARGET_LABEL = 'CHAMPION'
TEAM_NAME_COL = 'Team + year'

MODEL_FEATURES = ['WAB', 'ADJOE', 'ADJDE', 'EFG%', '1st time head coach', 'Won 1st conference tourney game']
Z_SCORED_FEATURES = ['WAB', 'ADJOE', 'ADJDE', 'EFG%']

MAX_ITERATIONS = 2000
REGULARIZATION_C = 0.3


def extract_year(team_string):
    match = re.search(r'(\d{4})', str(team_string))
    if match: return int(match.group(1))
    return np.nan


def apply_within_season_z_scores(df, season_groups=None):
    """Converts the continuous features to z-scores within each season (subtract the
    season's mean, divide by the season's std) so a team is measured against its own
    year's field rather than by raw values, which inflate across eras. Binary flags
    are left untouched. With no season_groups, the whole frame is one season."""
    if season_groups is None:
        season_groups = pd.Series(0, index=df.index)
    for col in Z_SCORED_FEATURES:
        grouped = df.groupby(season_groups)[col]
        season_mean = grouped.transform('mean')
        season_std = grouped.transform('std').replace(0, 1.0).fillna(1.0)
        df[col] = (df[col] - season_mean) / season_std
    return df


def convert_probability_to_american_odds(implied_probability_decimal):
    if implied_probability_decimal >= 1.0: return "N/A"
    if implied_probability_decimal <= 0.0: return "+100000"
    american_odds_value = (1.0 / implied_probability_decimal - 1.0) * 100.0
    return f"+{int(round(american_odds_value))}"


def print_formatted_table(dataframe):
    """Prints a nice grid-style table that accounts for Emoji visual width."""

    # Internal helper to calculate visual columns (🏆 takes 2 columns but len is 1)
    def get_visual_width(text):
        return len(text) + text.count('🏆')

    # 1. Calculate the max visual width needed for the Team column
    max_team_visual = max(dataframe[TEAM_NAME_COL].apply(get_visual_width))

    col_widths = {
        'Team': max_team_visual,
        'Seed': 6,
        'Pct': 12,
        'Odds': 12
    }

    # 2. Build the borders based on visual width
    border = "+" + "-" * (col_widths['Team'] + 2) + "+" + "-" * (col_widths['Seed'] + 2) + \
             "+" + "-" * (col_widths['Pct'] + 2) + "+" + "-" * (col_widths['Odds'] + 2) + "+"

    print(border)
    # Header (No emojis here, so standard padding works)
    header = f"| {'TEAM NAME':<{col_widths['Team']}} | {'SEED':<{col_widths['Seed']}} | {'PROBABILITY':<{col_widths['Pct']}} | {'IMPLIED ODDS':<{col_widths['Odds']}} |"
    print(header)
    print(border.replace("-", "="))

    # 3. Print Rows with Manual Padding Adjustment
    for _, row in dataframe.iterrows():
        team_str = row[TEAM_NAME_COL]
        seed = str(row['Seed'])
        pct = row['Display_Pct']
        odds = row['Simulated_Odds']

        # KEY FIX: Calculate how many actual spaces to add
        # (Total Width - Visual Width of this specific string)
        padding_needed = col_widths['Team'] - get_visual_width(team_str)
        formatted_team = team_str + (" " * padding_needed)

        row_str = f"| {formatted_team} | {seed:^{col_widths['Seed']}} | {pct:>{col_widths['Pct']}} | {odds:>{col_widths['Odds']}} |"
        print(row_str)

    print(border)


def evaluate_model(hist_df, features):
    """Leave-one-season-out cross-validation: hold out each season, train on the rest,
    and record where the model ranks that season's actual champion."""
    seasons = sorted(hist_df['Year'].unique())

    model_ranks = []
    seed_ranks = []
    per_season_rows = []

    for season in seasons:
        train_df = hist_df[hist_df['Year'] != season]
        test_df = hist_df[hist_df['Year'] == season]

        # Scaler is fit on the training seasons only; the held-out season is
        # transformed with it so no information leaks across the split.
        cv_scaler = StandardScaler()
        X_train = cv_scaler.fit_transform(train_df[features])
        X_test = cv_scaler.transform(test_df[features])

        cv_model = LogisticRegression(
            class_weight='balanced', max_iter=MAX_ITERATIONS, C=REGULARIZATION_C
        )
        cv_model.fit(X_train, train_df[TARGET_LABEL])

        champion_scores = cv_model.predict_proba(X_test)[:, 1]
        champ_position = int(np.flatnonzero(test_df[TARGET_LABEL].to_numpy() == 1)[0])

        # Rank by model score descending, ties broken by original row order
        model_order = np.argsort(-champion_scores, kind='stable')
        model_rank = int(np.flatnonzero(model_order == champ_position)[0]) + 1
        model_ranks.append(model_rank)

        # Seed-only baseline: rank by seed ascending, ties broken by original row order
        seed_order = np.argsort(test_df['Seed'].to_numpy(), kind='stable')
        seed_rank = int(np.flatnonzero(seed_order == champ_position)[0]) + 1
        seed_ranks.append(seed_rank)

        champion_name = test_df[TEAM_NAME_COL].iloc[champ_position]
        per_season_rows.append((int(season), champion_name, model_rank, len(test_df)))

    print("\n" + " " * 15 + "LEAVE-ONE-SEASON-OUT CROSS-VALIDATION")
    name_width = max(len(row[1]) for row in per_season_rows)
    print(f"\n{'SEASON':<8} | {'ACTUAL CHAMPION':<{name_width}} | MODEL RANK")
    print("-" * (8 + name_width + 16))
    for season, champion_name, model_rank, season_size in per_season_rows:
        print(f"{season:<8} | {champion_name:<{name_width}} | {model_rank:>4} / {season_size}")

    n_seasons = len(per_season_rows)

    def hit_counts(ranks):
        return (sum(r == 1 for r in ranks), sum(r <= 3 for r in ranks), sum(r <= 5 for r in ranks))

    model_top1, model_top3, model_top5 = hit_counts(model_ranks)
    seed_top1, seed_top3, seed_top5 = hit_counts(seed_ranks)

    print(f"\nModel:         top-1 {model_top1}/{n_seasons} | top-3 {model_top3}/{n_seasons} | top-5 {model_top5}/{n_seasons}")
    print(f"Seed baseline: top-1 {seed_top1}/{n_seasons} | top-3 {seed_top3}/{n_seasons} | top-5 {seed_top5}/{n_seasons}")
    print(f"Champion rank: mean {np.mean(model_ranks):.2f} | median {np.median(model_ranks):.1f}")


def main():
    print("Loading historical DNA database...")
    try:
        hist_df = pd.read_csv(HISTORICAL_FILE)
    except FileNotFoundError:
        print(f"[!] Error: Could not find {HISTORICAL_FILE}.")
        return

    hist_df['Year'] = hist_df[TEAM_NAME_COL].apply(extract_year)
    hist_df = hist_df.dropna(subset=['Year'])
    features = MODEL_FEATURES
    hist_df[features] = hist_df[features].fillna(0)
    hist_df = apply_within_season_z_scores(hist_df, hist_df['Year'])

    evaluate_model(hist_df, features)

    scaler = StandardScaler()
    X_hist_scaled = scaler.fit_transform(hist_df[features])

    final_model = LogisticRegression(
        class_weight='balanced', max_iter=MAX_ITERATIONS, C=REGULARIZATION_C
    )
    final_model.fit(X_hist_scaled, hist_df[TARGET_LABEL])

    print("\n" + " " * 15 + "2026 SELECTION SUNDAY MARKET ANALYSIS")

    try:
        field_2026 = pd.read_csv(FIELD_2026_FILE)
        full_field_size = len(field_2026)
        field_2026 = field_2026[field_2026['Seed'] <= 8].reset_index(drop=True)
        print(f"[Field Filter] Dropped {full_field_size - len(field_2026)} of {full_field_size} teams seeded 9-16 (model is trained on seeds 1-8 only).")

        field_2026[features] = field_2026[features].fillna(0)
        field_2026 = apply_within_season_z_scores(field_2026)
        X_2026_scaled = scaler.transform(field_2026[features])

        raw_dna_scores = final_model.predict_proba(X_2026_scaled)[:, 1]
        top_heavy_scores = raw_dna_scores ** 2
        total_top_heavy_pool = np.sum(top_heavy_scores)
        true_top_heavy_probabilities = top_heavy_scores / total_top_heavy_pool

        vegas_implied_probabilities = true_top_heavy_probabilities * 1.15

        field_2026['Vegas_Implied_Pct'] = vegas_implied_probabilities
        field_2026['Simulated_Odds'] = [convert_probability_to_american_odds(p) for p in vegas_implied_probabilities]
        field_2026['Display_Pct'] = field_2026['Vegas_Implied_Pct'].apply(lambda x: f"{x * 100:.2f}%")

        # Sort the results
        leaderboard = field_2026.sort_values(by='Vegas_Implied_Pct', ascending=False).reset_index(drop=True)

        # Apply the Trophy Label strictly to the first row (Rank 1)
        team_names_with_labels = [
            f"{leaderboard[TEAM_NAME_COL].iloc[i]} CHAMPION 🏆" if i == 0
            else leaderboard[TEAM_NAME_COL].iloc[i]
            for i in range(len(leaderboard))
        ]
        leaderboard[TEAM_NAME_COL] = team_names_with_labels

        # Call the custom formatting printer
        print_formatted_table(leaderboard)

        total_pool_pct = np.sum(vegas_implied_probabilities) * 100
        print(f"\n[Simulated book, includes {total_pool_pct - 100:.1f}% vig]")

    except FileNotFoundError:
        print(f"[!] {FIELD_2026_FILE} not found.")


if __name__ == "__main__":
    main()