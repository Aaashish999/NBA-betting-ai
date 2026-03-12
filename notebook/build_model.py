import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import os

print("🤖 Building NBA Prediction Model...")
print("=" * 50)

# Load the data
df = pd.read_csv("data/nba_games.csv")
df = df[(df['home_score'] > 0) & (df['away_score'] > 0)]
df = df.drop_duplicates()

print(f"📊 Working with {len(df)} games")

# ============================================
# BUILD ROLLING STATS (last 10 games average)
# ============================================
print("\n🔄 Calculating team stats...")

team_stats = {}

for idx, row in df.iterrows():
    for side, opp in [('home', 'away'), ('away', 'home')]:
        team = row[f'{side}_team']
        score_for = row[f'{side}_score']
        score_against = row[f'{opp}_score']

        if team not in team_stats:
            team_stats[team] = []

        team_stats[team].append({
            'game_idx': idx,
            'scored':   score_for,
            'allowed':  score_against,
            'won':      1 if score_for > score_against else 0
        })

def get_rolling_stats(team, before_idx, n=10):
    history = [g for g in team_stats.get(team, []) if g['game_idx'] < before_idx]
    recent = history[-n:] if len(history) >= 3 else history
    if not recent:
        return 110.0, 110.0, 0.5
    avg_scored  = np.mean([g['scored']  for g in recent])
    avg_allowed = np.mean([g['allowed'] for g in recent])
    win_rate    = np.mean([g['won']     for g in recent])
    return avg_scored, avg_allowed, win_rate

# ============================================
# CREATE FEATURES
# ============================================
print("⚙️  Building features for each game...")

features_list = []
labels = []

for idx, row in df.iterrows():
    h_scored, h_allowed, h_winrate = get_rolling_stats(row['home_team'], idx)
    a_scored, a_allowed, a_winrate = get_rolling_stats(row['away_team'], idx)

    features_list.append({
        'home_avg_scored':  h_scored,
        'home_avg_allowed': h_allowed,
        'home_win_rate':    h_winrate,
        'away_avg_scored':  a_scored,
        'away_avg_allowed': a_allowed,
        'away_win_rate':    a_winrate,
        'score_diff':       h_scored - a_scored,
        'defense_diff':     a_allowed - h_allowed,
        'winrate_diff':     h_winrate - a_winrate,
        'home_advantage':   1
    })
    labels.append(row['home_won'])

X = pd.DataFrame(features_list)
y = np.array(labels)

print(f"✅ Created {len(X)} feature rows!")

# ============================================
# TRAIN THE MODEL
# ============================================
print("\n🧠 Training the model...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# ============================================
# RESULTS
# ============================================
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

accuracy = accuracy_score(y_test, y_pred) * 100
baseline = y_test.mean() * 100

print(f"\n🎯 RESULTS:")
print(f"   ✅ Model Accuracy:          {accuracy:.1f}%")
print(f"   📊 Baseline (always home):  {baseline:.1f}%")
print(f"   🚀 Improvement:            +{accuracy - baseline:.1f}%")

# ============================================
# SAVE THE MODEL
# ============================================
os.makedirs("results", exist_ok=True)
joblib.dump(model,  "results/model.pkl")
joblib.dump(scaler, "results/scaler.pkl")

print(f"\n✅ Model saved to results/model.pkl")
print(f"✅ Scaler saved to results/scaler.pkl")
print(f"\n🎉 Phase 4 Complete! Your AI model is ready!")