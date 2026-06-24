import pandas as pd
import numpy as np

np.random.seed(42)

n = 1000

df = pd.DataFrame({
    "user_id": range(1, n + 1),
    "site": np.random.choice(["A", "B", "C"], n),
    "campaign_type": np.random.choice(["Promo", "Reminder", "News"], n),
    "device_os": np.random.choice(["Android", "iOS"], n),
    "hour_of_day": np.random.randint(0, 24, n),
    "day_of_week": np.random.randint(1, 8, n),
    "historical_open_rate": np.random.uniform(0, 1, n),
    "historical_push_count": np.random.randint(1, 100, n),
    "days_since_last_open": np.random.randint(0, 30, n),
    "segment": np.random.choice(["Gold", "Silver", "Bronze"], n),
    "target_opened": np.random.choice([0, 1], n)
})

df.to_csv("data/raw/openrate_mock.csv", index=False)

print("Dataset creado correctamente")