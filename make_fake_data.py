# make_fake_data.py
import pandas as pd
import numpy as np
import random

np.random.seed(42)

rows = []

for i in range(1000):
    timestamp = pd.Timestamp("2025-01-01") + pd.to_timedelta(i, unit="s")
    feeder_id = f"FDR-{random.randint(1,5)}"
    
    # Normal operation
    if random.random() < 0.7:  
        v_a, v_b, v_c = 230 + np.random.normal(0,1), 229 + np.random.normal(0,1), 231 + np.random.normal(0,1)
        i_a, i_b, i_c = 5 + np.random.normal(0,0.2), 5 + np.random.normal(0,0.2), 5 + np.random.normal(0,0.2)
        load_kw = i_a*220/1000 + i_b*220/1000 + i_c*220/1000
        last_gasp_flag = 0
        label = "normal"
    else:
        # Fault: big current drop or imbalance
        v_a, v_b, v_c = 230, 200, 240  # imbalance
        i_a, i_b, i_c = 5, 5, 0.5      # sudden drop on one phase
        load_kw = i_a*220/1000 + i_b*220/1000 + i_c*220/1000
        last_gasp_flag = random.choice([0,1])
        label = "fault"
    
    rows.append([timestamp, feeder_id, v_a, v_b, v_c, i_a, i_b, i_c, load_kw, last_gasp_flag, label])

df = pd.DataFrame(rows, columns=["timestamp","feeder_id","v_a","v_b","v_c","i_a","i_b","i_c","load_kw","last_gasp_flag","label"])
df.to_csv("data/fake_sample.csv", index=False)

print("Fake data saved to data/fake_sample.csv")
