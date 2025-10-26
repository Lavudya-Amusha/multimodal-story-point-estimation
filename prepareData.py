#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 16 12:50:21 2018

@author: bking
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import pickle
import pandas as pd
from sklearn.model_selection import train_test_split # <--- ADDED: For robust splitting
import numpy as np # Added for numpy usage (common in data prep)

# --- CORRECTED IMPORT ---
# from tensorflow.python.keras.preprocessing import sequence # OLD PATH
from tensorflow.keras.preprocessing import sequence # <--- CORRECTED PUBLIC PATH

# from helper import split_data # <--- REMOVED: Using sklearn's train_test_split instead

class prepareData():
    def __init__(self):
        
        # Load dictionary
        with open("helper/dictionary.pickle","rb") as f:
            dictionary = pickle.load(f)
        
        vocab_size = len(dictionary)
        
        # Load data
        data = pd.read_csv("data_csv/data")
        
        # --- INDEX CORRECTION ---
        # Reset index for clean splitting later
        y = data['point'].reset_index(drop=True) 
        
        # Load vectorizer
        with open("features/tf_idf_vectorizer.pickle","rb") as f:
            vectorizer = pickle.load(f)
        
        corpus = data[['project','concat']]
        
        # --- INDEX CORRECTION ---
        # Reset index for clean splitting later
        corpus = corpus.reset_index(drop=True)
                
        analyzer = vectorizer.build_analyzer() 
        
        # Convert text to tokens (list of strings)
        corpus['concat'] = corpus.apply(lambda x: analyzer(x[1]),axis=1)
                
        tmp = corpus.apply(lambda x: len(x[1]),axis=1)
        
        # Max sentence length
        sentence_size = max(tmp)
        
        # Map tokens to dictionary IDs (integers)
        corpus['concat'] = corpus.apply(lambda x: [dictionary.get(i) for i in x[1]],axis=1)
        
        
        # --- CRITICAL CHANGE: Use robust SKLEARN SPLITTING ---
        # We split the features (list of IDs) and the labels (y)
        X_split = corpus['concat'].values # Get the array of lists of IDs
        
        # Perform the split on the array of lists and the labels
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_split, y, test_size=0.2, random_state=42
        )
        
        # The values must be converted to lists of lists/arrays for pad_sequences
        # Note: y_train and y_test are already Pandas Series, which is fine.
        
        pad_id = 0       
        
        # Padding for Training Data
        x_train = sequence.pad_sequences(X_train_raw,
                                     maxlen=sentence_size,
                                     truncating='post',
                                     padding='post',
                                     value=pad_id)
        
        # Padding for Test Data
        x_test = sequence.pad_sequences(X_test_raw,
                                     maxlen=sentence_size,
                                     truncating='post',
                                     padding='post',
                                     value=pad_id)
        
        self.vocab_size = vocab_size
        self.sentence_size = sentence_size        
        self.x_train = x_train
        self.x_test = x_test
        self.y_train = np.asarray(y_train) # Convert labels to numpy array for TensorFlow
        self.y_test = np.asarray(y_test)   # Convert labels to numpy array for TensorFlow
