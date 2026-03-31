import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import re

# ==========================================
# 1. PERMANENT CONFIGURATION
# ==========================================
HISTORICAL_FILE = 'March Madness data - Sheet1.csv'
FIELD_2026_FILE = '2026_Tournament_Field - Sheet1.csv'
TARGET_LABEL = 'CHAMPION'
TEAM_NAME_COL = 'Team + year'

TREE_COUNT = 50
MAX_DEPTH = 3
LEAF_SAMPLES = 4


def extract_year(team_string):
    match = re.search(r'(\d{4})', str(team_string))
    if match: return int(match.group(1))
    return np.nan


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
        'Odds': 10
    }

    # 2. Build the borders based on visual width
    border = "+" + "-" * (col_widths['Team'] + 2) + "+" + "-" * (col_widths['Seed'] + 2) + \
             "+" + "-" * (col_widths['Pct'] + 2) + "+" + "-" * (col_widths['Odds'] + 2) + "+"

    print(border)
    # Header (No emojis here, so standard padding works)
    header = f"| {'TEAM NAME':<{col_widths['Team']}} | {'SEED':<{col_widths['Seed']}} | {'PROBABILITY':<{col_widths['Pct']}} | {'VEGAS ODDS':<{col_widths['Odds']}} |"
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


def main():
    print("Loading historical DNA database...")
    try:
        hist_df = pd.read_csv(HISTORICAL_FILE)
    except FileNotFoundError:
        print(f"[!] Error: Could not find {HISTORICAL_FILE}.")
        return

    hist_df['Year'] = hist_df[TEAM_NAME_COL].apply(extract_year)
    hist_df = hist_df.dropna(subset=['Year'])
    features = [col for col in hist_df.columns if col not in [TEAM_NAME_COL, TARGET_LABEL, 'Year']]
    hist_df[features] = hist_df[features].fillna(0)

    scaler = StandardScaler()
    X_hist_scaled = scaler.fit_transform(hist_df[features])

    final_model = RandomForestClassifier(
        n_estimators=TREE_COUNT, max_depth=MAX_DEPTH, min_samples_leaf=LEAF_SAMPLES,
        random_state=42, class_weight='balanced'
    )
    final_model.fit(X_hist_scaled, hist_df[TARGET_LABEL])

    print("\n" + " " * 15 + "2026 SELECTION SUNDAY MARKET ANALYSIS")

    try:
        field_2026 = pd.read_csv(FIELD_2026_FILE)
        X_2026 = field_2026[features].fillna(0)
        X_2026_scaled = scaler.transform(X_2026)

        raw_dna_scores = final_model.predict_proba(X_2026_scaled)[:, 1]
        top_heavy_scores = raw_dna_scores ** 2
        total_top_heavy_pool = np.sum(top_heavy_scores)
        true_top_heavy_probabilities = top_heavy_scores / total_top_heavy_pool

        vegas_implied_probabilities = []
        for index in range(len(true_top_heavy_probabilities)):
            current_team_prob = true_top_heavy_probabilities[index]
            current_team_seed = field_2026['Seed'].iloc[index]
            manipulated_prob = current_team_prob * 1.15
            if current_team_seed == 1:
                manipulated_prob = manipulated_prob * 1.35
            elif current_team_seed == 2:
                manipulated_prob = manipulated_prob * 1.15
            vegas_implied_probabilities.append(manipulated_prob)

        vegas_implied_probabilities = np.array(vegas_implied_probabilities)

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

        print(f"\n[Market Validation] Total Probability Pool: {np.sum(vegas_implied_probabilities) * 100:.1f}%")

    except FileNotFoundError:
        print(f"[!] {FIELD_2026_FILE} not found.")


if __name__ == "__main__":
    main()