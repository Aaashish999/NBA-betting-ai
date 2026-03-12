import pandas as pd
import numpy as np
import joblib

print("🔮 NBA Game Predictor")
print("=" * 50)

# Load saved model
model  = joblib.load("results/model.pkl")
scaler = joblib.load("results/scaler.pkl")
df     = pd.read_csv("data/nba_games.csv")
df     = df[(df['home_score'] > 0) & (df['away_score'] > 0)]

# Get last 10 games stats for any team
def get_team_recent_stats(team_name, n=10):
    home_games = df[df['home_team'] == team_name].tail(n)
    away_games = df[df['away_team'] == team_name].tail(n)

    scored  = list(home_games['home_score']) + list(away_games['away_score'])
    allowed = list(home_games['away_score']) + list(away_games['home_score'])
    wins    = list(home_games['home_won'])   + [1 - x for x in away_games['home_won']]

    recent = list(zip(scored, allowed, wins))[-n:]
    if not recent:
        return 110.0, 110.0, 0.5

    return (
        np.mean([r[0] for r in recent]),
        np.mean([r[1] for r in recent]),
        np.mean([r[2] for r in recent])
    )

def predict_game(home_team, away_team):
    h_scored, h_allowed, h_win = get_team_recent_stats(home_team)
    a_scored, a_allowed, a_win = get_team_recent_stats(away_team)

    features = pd.DataFrame([{
        'home_avg_scored':  h_scored,
        'home_avg_allowed': h_allowed,
        'home_win_rate':    h_win,
        'away_avg_scored':  a_scored,
        'away_avg_allowed': a_allowed,
        'away_win_rate':    a_win,
        'score_diff':       h_scored - a_scored,
        'defense_diff':     a_allowed - h_allowed,
        'winrate_diff':     h_win - a_win,
        'home_advantage':   1
    }])

    X_scaled  = scaler.transform(features)
    home_prob = model.predict_proba(X_scaled)[0][1]
    away_prob = 1 - home_prob
    winner    = home_team if home_prob > 0.5 else away_team
    confidence = max(home_prob, away_prob) * 100

    print(f"\n{'='*50}")
    print(f"🏀 {home_team} (HOME) vs {away_team} (AWAY)")
    print(f"{'='*50}")
    print(f"   🏠 {home_team}:  {home_prob*100:.1f}% chance to WIN")
    print(f"   ✈️  {away_team}: {away_prob*100:.1f}% chance to WIN")
    print(f"\n   🎯 PREDICTION: {winner} WINS")
    print(f"   📊 Confidence: {confidence:.0f}%")

    if confidence >= 65:
        print(f"   🟢 STRONG signal!")
    elif confidence >= 57:
        print(f"   🟡 MEDIUM signal")
    else:
        print(f"   🔴 WEAK signal - skip this one")

# ============================================
# PREDICT SOME GAMES!
# ============================================
predict_game("Boston Celtics", "Los Angeles Lakers")
predict_game("Oklahoma City Thunder", "Golden State Warriors")
predict_game("Denver Nuggets", "Miami Heat")

print("\n\n💡 TIP: Change the team names above to predict any game!")
print("🎉 Phase 5 Complete!")