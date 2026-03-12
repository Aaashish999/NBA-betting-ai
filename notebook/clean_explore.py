import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

print("🧹 Cleaning and Exploring NBA Data...")
print("=" * 50)

# Load the data we downloaded
df = pd.read_csv("data/nba_games.csv")
print(f"📊 Loaded {len(df)} games")

# ---- CLEAN IT ----
# Remove games with 0 scores
df = df[(df['home_score'] > 0) & (df['away_score'] > 0)]

# Remove duplicates
df = df.drop_duplicates()

print(f"✅ After cleaning: {len(df)} completed games")

# ---- EXPLORE IT ----
os.makedirs("results", exist_ok=True)

# 1. Home team win rate
home_win_rate = df['home_won'].mean() * 100
print(f"\n🏠 Home teams win: {home_win_rate:.1f}% of games")
print(f"   (Random guessing = 50%)")

# 2. Average total points
avg_total = df['total_points'].mean()
print(f"\n🏀 Average total points per game: {avg_total:.1f}")

# 3. Biggest wins
print(f"\n💪 Biggest wins of the season:")
biggest = df.nlargest(5, 'point_diff')[['date','home_team','away_team','home_score','away_score','point_diff']]
print(biggest.to_string(index=False))

# 4. Highest scoring games
print(f"\n🔥 Highest scoring games:")
highest = df.nlargest(5, 'total_points')[['date','home_team','away_team','home_score','away_score','total_points']]
print(highest.to_string(index=False))

# 5. Best home teams
print(f"\n🏆 Top 5 best home teams:")
home_wins = df.groupby('home_team')['home_won'].mean().sort_values(ascending=False)
for team, rate in home_wins.head(5).items():
    print(f"   {team}: {rate*100:.0f}% home win rate")

print(f"\n📉 Top 5 worst home teams:")
for team, rate in home_wins.tail(5).items():
    print(f"   {team}: {rate*100:.0f}% home win rate")

# ---- MAKE CHARTS ----
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor('#0a0a0f')

# Chart 1: Total points distribution
axes[0].hist(df['total_points'], bins=30, color='#00F5FF', edgecolor='#0a0a0f', alpha=0.8)
axes[0].set_title('Total Points Per Game', color='white', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Total Points', color='#aaa')
axes[0].set_ylabel('Number of Games', color='#aaa')
axes[0].set_facecolor('#111118')
axes[0].tick_params(colors='#aaa')
axes[0].axvline(avg_total, color='#FFD700', linewidth=2, label=f'Average: {avg_total:.0f}')
axes[0].legend(facecolor='#222', labelcolor='white')

# Chart 2: Home win rates
top_teams = home_wins.head(15)
colors = ['#00F5FF' if v > 0.55 else '#FFD700' if v > 0.45 else '#FF6B6B' for v in top_teams.values]
axes[1].barh(range(len(top_teams)), top_teams.values * 100, color=colors)
axes[1].set_yticks(range(len(top_teams)))
axes[1].set_yticklabels(top_teams.index, color='white', fontsize=8)
axes[1].set_title('Home Win Rate by Team (%)', color='white', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Win Rate %', color='#aaa')
axes[1].set_facecolor('#111118')
axes[1].tick_params(colors='#aaa')
axes[1].axvline(50, color='white', linewidth=1, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig("results/exploration_charts.png", dpi=150, bbox_inches='tight', facecolor='#0a0a0f')

print(f"\n✅ Chart saved to results/exploration_charts.png")
print(f"\n🎯 KEY INSIGHT:")
print(f"   Home teams win {home_win_rate:.1f}% of games!")
print(f"   Average total points: {avg_total:.1f}")