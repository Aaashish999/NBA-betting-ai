import pandas as pd
import os
from datetime import date

print("📊 NBA Bet Tracker")
print("=" * 50)

tracker_file = "results/bet_tracker.csv"

# Create tracker if it doesn't exist
if not os.path.exists(tracker_file):
    pd.DataFrame(columns=[
        'date',
        'home_team',
        'away_team',
        'model_pick',
        'confidence_pct',
        'actual_winner',
        'correct',
        'notes'
    ]).to_csv(tracker_file, index=False)
    print("✅ Created new tracker file!")

# Load existing tracker
tracker = pd.read_csv(tracker_file)

# ---- ADD YOUR PREDICTIONS HERE ----
new_entries = [
    {
        'date':           '2024-03-01',
        'home_team':      'Boston Celtics',
        'away_team':      'Los Angeles Lakers',
        'model_pick':     'Boston Celtics',
        'confidence_pct': 70,
        'actual_winner':  'Boston Celtics',
        'correct':        1,
        'notes':          'Strong home record, high confidence'
    },
    {
        'date':           '2024-03-02',
        'home_team':      'Denver Nuggets',
        'away_team':      'Miami Heat',
        'model_pick':     'Denver Nuggets',
        'confidence_pct': 60,
        'actual_winner':  'Miami Heat',
        'correct':        0,
        'notes':          'Model was wrong this time'
    },
    {
        'date':           '2024-03-03',
        'home_team':      'Oklahoma City Thunder',
        'away_team':      'Golden State Warriors',
        'model_pick':     'Golden State Warriors',
        'confidence_pct': 53,
        'actual_winner':  '',
        'correct':        '',
        'notes':          'Weak signal - skipped'
    },
]

tracker = pd.concat([tracker, pd.DataFrame(new_entries)], ignore_index=True)
tracker = tracker.drop_duplicates(subset=['date','home_team','away_team'])
tracker.to_csv(tracker_file, index=False)

# ---- SHOW YOUR STATS ----
completed = tracker[tracker['correct'] != ''].copy()
completed['correct'] = pd.to_numeric(completed['correct'])

if len(completed) > 0:
    win_rate  = completed['correct'].mean() * 100
    strong    = completed[completed['confidence_pct'] >= 65]
    strong_wr = strong['correct'].mean() * 100 if len(strong) > 0 else 0

    print(f"\n📈 YOUR TRACKER STATS:")
    print(f"   Total predictions:        {len(completed)}")
    print(f"   Correct predictions:      {int(completed['correct'].sum())}")
    print(f"   Overall win rate:         {win_rate:.1f}%")
    print(f"   High confidence win rate: {strong_wr:.1f}%")
    print(f"   High confidence picks:    {len(strong)}")

    print(f"\n📋 All tracked games:")
    print(tracker[['date','home_team','away_team','model_pick','confidence_pct','actual_winner','correct']].to_string(index=False))

print(f"\n✅ Tracker saved to results/bet_tracker.csv")
print(f"\n💡 Open bet_tracker.csv in Excel to track every game!")
print(f"   After each real game fill in 'actual_winner' and 'correct'")
print(f"\n🎉 Phase 6 Complete!")