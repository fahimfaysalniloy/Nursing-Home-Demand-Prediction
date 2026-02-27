# -*- coding: utf-8 -*-
"""
Created on Thu Jan 15 10:51:58 2026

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
# PROVIDER DATA AVAILABILITY CHECKER (1096 DAYS)
# =================================================================

# Input your provider numbers here
check_providers = [
    "525549", "365936", "165499", "225653", "395023", "15204", 
    "315209", "105866", "335448", "335208", "335069", "185469", 
    "145668", "265336", "185461", "145708", "365666", 
    "365514", "395041", "145760", "155207", "445483", 
    "675756", "255210", "105803", "435042", "555809", "555245","195544"
]

def validate_1096_days(df, prov_list):
    results = []
    
    # Ensure PROVNUM is treated as a string for matching
    df_copy = df.copy()
    df_copy['PROVNUM'] = df_copy['PROVNUM'].astype(str).str.replace(r'\.0$', '', regex=True)
    
    print(f"{'PROVNUM':<12} | {'DAYS FOUND':<12} | {'STATUS'}")
    print("-" * 40)
    
    for prov in prov_list:
        # Count the number of rows for this specific provider
        day_count = len(df_copy[df_copy["PROVNUM"] == str(prov)])
        
        # Check against the 1096 day threshold
        if day_count >= 1096:
            status = "✅ Available"
        else:
            status = f"❌ Insufficient ({day_count} days)"
            
        print(f"{prov:<12} | {day_count:<12} | {status}")
        results.append({"PROVNUM": prov, "Days": day_count, "Status": status})
    
    return pd.DataFrame(results)

# Execute the check
availability_report = validate_1096_days(final_df, check_providers)