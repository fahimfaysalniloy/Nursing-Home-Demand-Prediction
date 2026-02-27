# -*- coding: utf-8 -*-
"""
Created on Wed Jan 14 14:53:40 2026

@author: ffa189
"""
import pandas as pd
import random
from pathlib import Path
import os

# =================================================================
# 1. LOAD AND PREPROCESS DATA
# =================================================================
root_path = 'Nursing Hour Prediction(All Data)'
csv_files = list(Path(root_path).glob('**/*.csv'))
df_list = [pd.read_csv(f, encoding='latin1') for f in csv_files]
final_df = pd.concat(df_list, ignore_index=True)

# Clean Provider Numbers
final_df['PROVNUM'] = final_df['PROVNUM'].astype(str).str.replace(r'\.0$', '', regex=True)

# =================================================================
# 2. IDENTIFY ROBUST PROVIDERS (>= 1090 DAYS)
# =================================================================
# Count days per provider
provider_counts = final_df.groupby(['PROVNUM', 'PROVNAME', 'COUNTY_NAME', 'STATE']).size().reset_index(name='day_count')

# Filter for the 1090-day requirement
robust_providers = provider_counts[provider_counts['day_count'] >= 1090].copy()

# Helper to format output strings
def format_prov(row):
    return f"ID: {row['PROVNUM']} | Name: {row['PROVNAME']} | County: {row['COUNTY_NAME']} | State: {row['STATE']}"

# Create Output Directory
output_folder = "Experiment_Provider_Lists"
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# =================================================================
# 3. EXPERIMENT SEARCH FUNCTIONS
# =================================================================

# --- Exp 1: Random 30 Providers ---
exp1_list = robust_providers.sample(n=min(30, len(robust_providers)), random_state=42)
exp1_list.to_csv(f"{output_folder}/Exp1_Random_30.csv", index=False)

# --- Exp 2: 10 Sets of Same-County Providers (5 to 10 per set) ---
exp2_sets = []
# Group by State and County to ensure uniqueness
county_groups = robust_providers.groupby(['STATE', 'COUNTY_NAME'])

eligible_counties = []
for (state, county), group in county_groups:
    if len(group) >= 5:
        eligible_counties.append((state, county))

random.shuffle(eligible_counties)
selected_counties = eligible_counties[:10]

# --- Exp 3: 10 Sets of Same-State/Different-County Providers ---
exp3_sets = []
state_groups = robust_providers.groupby('STATE')

eligible_states = []
for state, group in state_groups:
    # Check if state has at least 10 providers across different counties
    if len(group) >= 10:
        eligible_states.append(state)

random.shuffle(eligible_states)
selected_states = eligible_states[:10]

# --- Exp 4: 5 Sets of 30 Random Providers ---
exp4_sets = [robust_providers.sample(n=30) for _ in range(5)]

# =================================================================
# 4. PRINTING AND DISPLAYING RESULTS
# =================================================================

print(f"{'='*60}\nEXPERIMENT 1: RANDOM 30 PROVIDERS\n{'='*60}")
for _, row in exp1_list.iterrows():
    print(format_prov(row))

print(f"\n{'='*60}\nEXPERIMENT 2: 10 COUNTY CLUSTERS (Same County)\n{'='*60}")
for i, (state, county) in enumerate(selected_counties, 1):
    group = robust_providers[(robust_providers['STATE'] == state) & (robust_providers['COUNTY_NAME'] == county)]
    # Take up to 10
    sample_size = min(len(group), 10)
    subset = group.sample(n=sample_size)
    print(f"\nSet {i}: {county}, {state} ({sample_size} providers)")
    for _, row in subset.iterrows():
        print(f"  - {format_prov(row)}")
    subset.to_csv(f"{output_folder}/Exp2_County_Set_{i}.csv", index=False)

print(f"\n{'='*60}\nEXPERIMENT 3: 10 STATE CLUSTERS (Different Counties)\n{'='*60}")
for i, state in enumerate(selected_states, 1):
    group = robust_providers[robust_providers['STATE'] == state]
    sample_size = min(len(group), 30) # Targeting larger pools for states
    subset = group.sample(n=sample_size)
    print(f"\nSet {i}: State {state} ({sample_size} providers)")
    for _, row in subset.iterrows():
        print(f"  - {format_prov(row)}")
    subset.to_csv(f"{output_folder}/Exp3_State_Set_{i}.csv", index=False)

print(f"\n{'='*60}\nEXPERIMENT 4: 5 RANDOM SETS OF 30\n{'='*60}")
for i, subset in enumerate(exp4_sets, 1):
    print(f"\nRandom Set {i}")
    subset.to_csv(f"{output_folder}/Exp4_Random_Set_{i}.csv", index=False)
    for _, row in subset.iloc[:5].iterrows(): # Print first 5 as preview
        print(f"  - {format_prov(row)}")
    print("  ... (See CSV for full list)")

print(f"\n✅ All lists generated and saved as tables in the '{output_folder}' folder.")