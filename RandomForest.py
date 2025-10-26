#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 16 14:46:27 2018

@author: bking
"""

from sklearn.ensemble import RandomForestRegressor
import pandas as pd
import pickle
import numpy as np 
from sklearn.model_selection import train_test_split # <--- KEEP THIS IMPORT

from scipy import sparse
from sklearn.metrics import mean_squared_error,mean_absolute_error,median_absolute_error

# from helper import split_data # <--- COMMENT OUT / REMOVE THIS LINE

import argparse

# --- Argument Parsing (unchanged) ---
parser = argparse.ArgumentParser()
parser.add_argument('--size', default='100', type=str, help='Size of embedding') 
parser.add_argument('--feature_name', default='word2vec_ave', type=str, help='Feature Name word2vec_ave or doc2vec') 
args = parser.parse_args()
feature_name = args.feature_name

size = int(args.size)

# --- Feature Loading and Index Reset (CRITICAL FIX) ---
# Load features (x) and reset index to ensure clean alignment
x = pd.read_csv("features/"+feature_name+"_"+str(size)+".csv", index_col=0, low_memory=False).reset_index(drop=True)

print("================== Random Forest Regressor ===============================")
parser.print_help()
print("==========================================================================")

def RandomForestmodel(size, x):
    
    # --- Label Loading and Index Reset (CRITICAL FIX) ---
    data_csv = pd.read_csv("data_csv/data", low_memory=False)
    
    # Load labels (y) and reset index to ensure clean alignment with 'x'
    y = data_csv['point'].reset_index(drop=True)
    
    # --- Separate Features (X) and Project Column (Meta) ---
    # The actual features are all but the last column ('project' is the last one)
    X = x.iloc[:, :-1]
    
    # --- Split Data (CRITICAL CHANGE) ---
    # We use scikit-learn's train_test_split which correctly aligns X and y by index
    # We split the features (X) and the entire original feature set (x) for later evaluation
    
    # Split the features (X) and labels (y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42 # Using a fixed random_state for reproducibility
    )
    
    # Get the corresponding 'x' (which includes the 'project' column) for testing
    # This requires using the index from the split.
    x_test = x.loc[X_test.index]
    
    # --- Train Model ---
    rf = RandomForestRegressor(random_state = 99)
    rf.fit(X_train, y_train) # Train on pure features (X_train)
    
    # --- Predict ---
    y_pred = rf.predict(X_test) # Predict on pure features (X_test)
    
    # --- Evaluation (Total) ---
    result_total = dict()
    result_total['MSE'] = mean_squared_error(y_pred, y_test)
    result_total['MAE'] = mean_absolute_error(y_pred, y_test)
    result_total['MdAE'] = median_absolute_error(y_pred, y_test)
    
    print("Mean Absolute Error: ", mean_absolute_error(y_pred, y_test))
    print("Median Absolute Error: ", median_absolute_error(y_pred, y_test))
    print("Mean Squared Error: ", mean_squared_error(y_pred, y_test))
    
    # --- Evaluation (Per Project) ---
    print("Evaluation on each project")
    tmp = pd.DataFrame()
    # x_test is expected to contain the 'project' column
    tmp['project'] = x_test['project'].reset_index(drop=True) 
    tmp['pred'] = y_pred
    tmp['truth'] = y_test.reset_index(drop=True)
    
    # The FutureWarning related to .apply() is outside this scope but is generally fine for now.
    result_each = tmp.groupby(by='project').apply(lambda col: mean_squared_error(col.pred,col.truth)).to_frame(name='MSE')
    result_each['MAE'] = tmp.groupby(by='project').apply(lambda col: mean_absolute_error(col.pred,col.truth))
    result_each['MdAE'] = tmp.groupby(by='project').apply(lambda col: median_absolute_error(col.pred,col.truth))
    
    # Save the model
    with open('models/RF_'+feature_name+'_'+str(size)+'.pickle', 'wb') as f:
        pickle.dump(rf, f)
        
    return (result_each, result_total)

def main():
    # Pass the already loaded and index-corrected x to the model function
    RandomForestmodel(size, x)
    
if __name__ == "__main__":
    main()
