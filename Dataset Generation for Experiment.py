# -*- coding: utf-8 -*-
"""
Created on Wed Jan 14 15:50:32 2026

@author: ffa189
"""

import pandas as pd
import random
import os
from pathlib import Path

# =================================================================
# 1. LOAD AND PREPROCESS DATA
# =================================================================
root_path = 'Nursing Hour Prediction(All Data)'
csv_files = list(Path(root_path).glob('**/*.csv'))
df_list = [pd.read_csv(f, encoding='latin1') for f in csv_files]
final_df = pd.concat(df_list, ignore_index=True)

# Clean Provider Numbers to ensure string consistency
final_df['PROVNUM'] = final_df['PROVNUM'].astype(str).str.replace(r'\.0$', '', regex=True)

# =================================================================
# 2. IDENTIFY ROBUST PROVIDERS (>= 1090 DAYS)
# =================================================================
# Group to find unique providers and their metadata
provider_metadata = final_df.groupby(['PROVNUM', 'PROVNAME', 'COUNTY_NAME', 'STATE']).size().reset_index(name='day_count')

# Filter for the 1090-day requirement
robust_providers = provider_metadata[provider_metadata['day_count'] >= 1090].copy()

# =================================================================
# 3. GENERATE PROVIDER LISTS FOR ALL STATES
# =================================================================
# Create a root directory for state-specific experiments
all_states_folder = "Experiment_All_States_Providers"
if not os.path.exists(all_states_folder):
    os.makedirs(all_states_folder)

state_summary = []

# Get unique list of states
unique_states = sorted(robust_providers['STATE'].unique())

print(f"{'='*70}")
print(f"{'STATE':<10} | {'ROBUST PROVS FOUND':<20} | {'STATUS'}")
print(f"{'-'*70}")

for state in unique_states:
    # Filter robust providers for the specific state
    state_pool = robust_providers[robust_providers['STATE'] == state].copy()
    prov_count = len(state_pool)
    
    # Determine sample size (up to 30)
    sample_size = min(30, prov_count)
    
    # Randomly select providers from the state pool
    state_sample = state_pool.sample(n=sample_size, random_state=42)
    
    # Save to state-specific CSV
    file_name = f"State_{state}_Robust_Providers.csv"
    file_path = os.path.join(all_states_folder, file_name)
    state_sample.to_csv(file_path, index=False)
    
    # Log summary info
    state_summary.append({
        'State': state,
        'Total_Robust_Found': prov_count,
        'Sample_Size_Saved': sample_size
    })
    
    status = "Target 30 Met" if sample_size == 30 else "All Available Saved"
    print(f"{state:<10} | {prov_count:<20} | {status}")

# =================================================================
# 4. FINAL OUTPUT SUMMARY
# =================================================================
summary_df = pd.DataFrame(state_summary)
summary_df.to_csv(f"{all_states_folder}/_Global_State_Summary.csv", index=False)

print(f"\n{'='*70}")
print(f"✅ COMPLETED: Lists generated for {len(unique_states)} states.")
print(f"📂 Location: '{all_states_folder}'")
print(f"📝 A global summary table has been saved as '_Global_State_Summary.csv'")
print(f"{'='*70}")

# Display a few rows of the final summary for verification
print("\nPreview of Summary Table:")
print(summary_df.head(10))