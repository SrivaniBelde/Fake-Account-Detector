# save as create_better_data.py
import pandas as pd
import numpy as np
import os

print("🚀 Creating realistic fake account dataset...")

np.random.seed(42)
n_samples = 15000

# Real accounts: high followers, low following, complete profiles
real_indices = np.random.choice(n_samples, size=3750, replace=False)

# Create more realistic patterns
data = {
    'Followers': np.zeros(n_samples),
    'Following': np.zeros(n_samples),
    'Following/Followers': np.zeros(n_samples),
    'Posts': np.zeros(n_samples),
    'Posts/Followers': np.zeros(n_samples),
    'Bio': np.zeros(n_samples),
    'Profile Picture': np.zeros(n_samples),
    'External Link': np.zeros(n_samples),
    'Mutual Friends': np.zeros(n_samples),
    'Threads': np.zeros(n_samples),
    'Labels': ['Real'] * n_samples
}

# Real accounts pattern
data['Followers'][real_indices] = np.random.randint(1000, 10000, 3750)
data['Following'][real_indices] = np.random.randint(50, 500, 3750)
data['Following/Followers'][real_indices] = np.random.uniform(0.01, 0.5, 3750)
data['Posts'][real_indices] = np.random.randint(100, 1000, 3750)
data['Posts/Followers'][real_indices] = np.random.uniform(0.1, 1.0, 3750)
data['Bio'][real_indices] = 1
data['Profile Picture'][real_indices] = 1
data['External Link'][real_indices] = np.random.choice(
    [0, 1], 3750, p=[0.3, 0.7])
data['Mutual Friends'][real_indices] = np.random.randint(10, 100, 3750)
data['Threads'][real_indices] = 1

# Fake accounts pattern (bots, spam, scam)
fake_indices = np.setdiff1d(np.arange(n_samples), real_indices)

# Bots (25%)
bot_indices = fake_indices[:3750]
data['Labels'][bot_indices] = 'Bot'
data['Followers'][bot_indices] = np.random.randint(0, 100, 3750)
data['Following'][bot_indices] = np.random.randint(1000, 5000, 3750)
data['Following/Followers'][bot_indices] = np.random.uniform(10, 100, 3750)
data['Posts'][bot_indices] = np.random.randint(0, 10, 3750)
data['Posts/Followers'][bot_indices] = np.random.uniform(0, 0.01, 3750)
data['Bio'][bot_indices] = 0
data['Profile Picture'][bot_indices] = 0
data['External Link'][bot_indices] = 0
data['Mutual Friends'][bot_indices] = np.random.randint(0, 5, 3750)
data['Threads'][bot_indices] = 0

# Spam (25%)
spam_indices = fake_indices[3750:7500]
data['Labels'][spam_indices] = 'Spam'
data['Followers'][spam_indices] = np.random.randint(100, 1000, 3750)
data['Following'][spam_indices] = np.random.randint(500, 2000, 3750)
data['Following/Followers'][spam_indices] = np.random.uniform(1, 10, 3750)
data['Posts'][spam_indices] = np.random.randint(10, 100, 3750)
data['Posts/Followers'][spam_indices] = np.random.uniform(0.01, 0.1, 3750)
data['Bio'][spam_indices] = np.random.choice([0, 1], 3750, p=[0.7, 0.3])
data['Profile Picture'][spam_indices] = 1
data['External Link'][spam_indices] = 1
data['Mutual Friends'][spam_indices] = np.random.randint(0, 10, 3750)
data['Threads'][spam_indices] = 0

# Scam (25%)
scam_indices = fake_indices[7500:]
data['Labels'][scam_indices] = 'Scam'
data['Followers'][scam_indices] = np.random.randint(500, 5000, 3750)
data['Following'][scam_indices] = np.random.randint(100, 1000, 3750)
data['Following/Followers'][scam_indices] = np.random.uniform(0.1, 2, 3750)
data['Posts'][scam_indices] = np.random.randint(50, 500, 3750)
data['Posts/Followers'][scam_indices] = np.random.uniform(0.05, 0.5, 3750)
data['Bio'][scam_indices] = 1
data['Profile Picture'][scam_indices] = 1
data['External Link'][scam_indices] = 1
data['Mutual Friends'][scam_indices] = np.random.randint(0, 20, 3750)
data['Threads'][scam_indices] = 1

df = pd.DataFrame(data)

# Create data directory if it doesn't exist
if not os.path.exists('data'):
    os.makedirs('data')

# Save to CSV
df.to_csv('data/LIMFADD.csv', index=False)
print("✅ Realistic dataset created at: data/LIMFADD.csv")
print(f"📊 Dataset shape: {df.shape}")
print("🎯 Label distribution:")
print(df['Labels'].value_counts())
