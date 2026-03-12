import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib
import os

print("🚀 Upgrading NBA Prediction Model...")
print("=" * 50)

# Load the data
df = pd.read_csv("data/nba_games.csv")
df = df[(df['home_score'] > 0) & (df['away_score'] > 0)]
df = df.drop_duplicates()
df = df.reset_index(drop=True)

print(f"📊 Working with {len(df)} games")

# ============================================
# UPGRADE 1: ADD WINNING STREAKS
# ============================================
print("\n🔥 Adding winning streaks...")

team_streaks = {}

def get_streak(team, before_idx):
    history = [g for g in team_streaks.get(team, []) if g['game_idx'] < before_idx]
    if not history:
        return 0
    streak = 0
    for g in reversed(history):
        if g['won'] == 1:
            streak += 1
        else:
            break
    return streak

# ============================================
# UPGRADE 2: ADD LAST 5 GAMES FORM
# ============================================
print("📈 Adding recent form (last 5 games)...")

team_stats = {}

for idx, row in df.iterrows():
    for side, opp in [('home', 'away'), ('away', 'home')]:
        team = row[f'{side}_team']
        score_for = row[f'{side}_score']
        score_against = row[f'{opp}_score']
        won = 1 if score_for > score_against else 0

        if team not in team_stats:
            team_stats[team] = []
            team_streaks[team] = []

        team_stats[team].append({
            'game_idx': idx,
            'scored':   score_for,
            'allowed':  score_against,
            'won':      won
        })
        team_streaks[team].append({
            'game_idx': idx,
            'won':      won
        })

def get_rolling_stats(team, before_idx, n=10):
    history = [g for g in team_stats.get(team, []) if g['game_idx'] < before_idx]
    recent = history[-n:] if len(history) >= 3 else history
    if not recent:
        return 110.0, 110.0, 0.5
    return (
        np.mean([g['scored']  for g in recent]),
        np.mean([g['allowed'] for g in recent]),
        np.mean([g['won']     for g in recent])
    )

def get_last5_winrate(team, before_idx):
    history = [g for g in team_stats.get(team, []) if g['game_idx'] < before_idx]
    recent = history[-5:] if len(history) >= 5 else history
    if not recent:
        return 0.5
    return np.mean([g['won'] for g in recent])

# ============================================
# BUILD UPGRADED FEATURES
# ============================================
print("⚙️  Building upgraded features...")

features_list = []
labels = []

for idx, row in df.iterrows():
    h_scored, h_allowed, h_winrate = get_rolling_stats(row['home_team'], idx)
    a_scored, a_allowed, a_winrate = get_rolling_stats(row['away_team'], idx)
    h_streak  = get_streak(row['home_team'], idx)
    a_streak  = get_streak(row['away_team'], idx)
    h_last5   = get_last5_winrate(row['home_team'], idx)
    a_last5   = get_last5_winrate(row['away_team'], idx)

    features_list.append({
        # Basic stats
        'home_avg_scored':  h_scored,
        'home_avg_allowed': h_allowed,
        'home_win_rate':    h_winrate,
        'away_avg_scored':  a_scored,
        'away_avg_allowed': a_allowed,
        'away_win_rate':    a_winrate,
        # Difference features
        'score_diff':       h_scored - a_scored,
        'defense_diff':     a_allowed - h_allowed,
        'winrate_diff':     h_winrate - a_winrate,
        # NEW: Streaks
        'home_streak':      h_streak,
        'away_streak':      a_streak,
        'streak_diff':      h_streak - a_streak,
        # NEW: Last 5 form
        'home_last5':       h_last5,
        'away_last5':       a_last5,
        'last5_diff':       h_last5 - a_last5,
        # Home advantage
        'home_advantage':   1
    })
    labels.append(row['home_won'])

X = pd.DataFrame(features_list)
y = np.array(labels)

print(f"✅ Created {len(X)} rows with {len(X.columns)} features!")

# ============================================
# TRAIN UPGRADED MODEL
# ============================================
print("\n🧠 Training upgraded model...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred) * 100
baseline = y_test.mean() * 100

print(f"\n🎯 UPGRADED RESULTS:")
print(f"   ✅ New Model Accuracy:      {accuracy:.1f}%")
print(f"   📊 Baseline (always home): {baseline:.1f}%")
print(f"   🚀 Improvement:           +{accuracy - baseline:.1f}%")

# Save upgraded model
joblib.dump(model,  "results/model.pkl")
joblib.dump(scaler, "results/scaler.pkl")

print(f"\n✅ Upgraded model saved!")
print(f"\n🎉 Phase 7 Complete!")
print(f"🏆 YOU HAVE BUILT A COMPLETE NBA BETTING ANALYSIS SYSTEM!")