#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 16 14:46:27 2018

@author: bking
"""
from catboost import CatBoostRegressor
import pandas as pd
from sklearn.model_selection import train_test_split # <--- KEEP THIS IMPORT

from scipy import sparse
from sklearn.metrics import mean_squared_error,mean_absolute_error,median_absolute_error
# from helper import split_data # <--- REMOVE THIS LINE

import argparse
import pickle # <--- ADD THIS IMPORT

parser = argparse.ArgumentParser()
parser.add_argument('--size', default='100', type=str, help='Size of embedding') 
parser.add_argument('--feature_name', default='word2vec_ave', type=str, help='Feature Name word2vec_ave or doc2vec') 
args = parser.parse_args()
feature_name = args.feature_name

size = int(args.size)
# Fix for IndexingError: reset the index after loading features
x = pd.read_csv("features/"+feature_name+"_"+str(size)+".csv",index_col=0,low_memory=False).reset_index(drop=True)

print("====================== CatBoost Regressor ================================")
parser.print_help()
print("==========================================================================")


def catBoostmodel(size,x):
    data_csv = pd.read_csv("data_csv/data",low_memory=False)
    
    # Fix for IndexingError: reset the index after loading labels
    y = data_csv['point'].reset_index(drop=True)
    
    # Separate Features (X) and Project Column (Meta)
    X = x.iloc[:, :-1]
    
    # CRITICAL CHANGE: Use standard train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42 
    )
    
    # Get the corresponding 'x' (which includes the 'project' column) for testing
    x_test = x.loc[X_test.index]

    
    catboost = CatBoostRegressor(random_seed=99, verbose=0) # Add verbose=0 to silence training output
    print("Starting CatBoost Training (This may take a few minutes)...")
    catboost.fit(X_train,y_train)
    print("Training Complete.")
    
    y_pred = catboost.predict(X_test)
    
    
    result_total = dict()
    result_total['MSE'] = mean_squared_error(y_pred,y_test)
    result_total['MAE'] = mean_absolute_error(y_pred,y_test)
    result_total['MdAE']= median_absolute_error(y_pred,y_test)
    
    print("Mean Absolute Error: ",mean_absolute_error(y_pred,y_test))
    print("Median Absolute Error: ",median_absolute_error(y_pred,y_test))
    print("Mean Squared Error: ",mean_squared_error(y_pred,y_test))
    
    print("Evaluation on each project")
    tmp = pd.DataFrame()
    tmp['project'] = x_test['project'].reset_index(drop=True)
    tmp['pred'] = y_pred
    tmp['truth'] = y_test.reset_index(drop=True)
    
    result_each = tmp.groupby(by='project').apply(lambda col: mean_squared_error(col.pred,col.truth)).to_frame(name='MSE')
    result_each['MAE'] = tmp.groupby(by='project').apply(lambda col: mean_absolute_error(col.pred,col.truth))
    result_each['MdAE'] = tmp.groupby(by='project').apply(lambda col: median_absolute_error(col.pred,col.truth))
    
    # Save the model
    with open('models/CATB_'+feature_name+'_'+str(size)+'.pickle', 'wb') as f:
        pickle.dump(catboost, f)
        
    return (result_each,result_total)

def main():
    catBoostmodel(size,x)
    
if __name__ == "__main__":
    main()
