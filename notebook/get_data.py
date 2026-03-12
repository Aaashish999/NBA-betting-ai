import pandas as pd
import os

print("🏀 Starting NBA Data Download...")
print("Downloading from Basketball Reference...")
print("=" * 50)

# Download 2023-24 NBA season game data directly
url = "https://www.basketball-reference.com/leagues/NBA_2024_games-october.html"

all_games = []
months = ["october", "november", "december", "january", "february", "march", "april"]

for month in months:
    try:
        url = f"https://www.basketball-reference.com/leagues/NBA_2024_games-{month}.html"
        tables = pd.read_html(url)
        df_month = tables[0]
        all_games.append(df_month)
        print(f"✅ Downloaded {month} data!")
    except Exception as e:
        print(f"⚠️ Skipping {month}: {e}")

# Combine all months
df = pd.concat(all_games, ignore_index=True)

# Clean it up
df = df[["Date", "Visitor/Neutral", "PTS", "Home/Neutral", "PTS.1"]]
df.columns = ["date", "away_team", "away_score", "home_team", "home_score"]

# Remove rows with no score yet
df = df.dropna(subset=["home_score", "away_score"])
df = df[df["home_score"] != "PTS"]

# Fix types
df["home_score"] = df["home_score"].astype(int)
df["away_score"] = df["away_score"].astype(int)

# Add useful columns
df["home_won"] = (df["home_score"] > df["away_score"]).astype(int)
df["total_points"] = df["home_score"] + df["away_score"]
df["point_diff"] = df["home_score"] - df["away_score"]

# Save it
os.makedirs("data", exist_ok=True)
df.to_csv("data/nba_games.csv", index=False)

print()
print("=" * 50)
print("🎉 SUCCESS! Here is what we downloaded:")
print(f"   📊 Total games:   {len(df)}")
print(f"   📅 First game:    {df['date'].min()}")
print(f"   📅 Last game:     {df['date'].max()}")
print(f"   🏀 Total teams:   {df['home_team'].nunique()}")
print()
print("✅ File saved as: data/nba_games.csv")
print("✅ Open that file to see your data!")