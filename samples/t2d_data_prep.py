import sys
import pickle
import numpy as np
import pandas as pd


class data_prep:
    def __init__(self, filepath_model_params='model/model.pkl'):
        self.load_znorm_params(filepath_model_params)

    
    def load_znorm_params(self, filepath_model_params):
        with open(filepath_model_params, 'rb') as file:
            model_params = pickle.load(file)
            self.features = model_params['features'].astype(str).tolist()
            self.zscaler = model_params['zscaler']


    def check_input_data(self, X_raw):
        X = X_raw.copy()
        is_full = set(self.features).issubset(list(X.columns))
        if not is_full:
            sys.exit(f'Error: The following columns are missing from the data: {set(self.features) - set(list(X.columns))}.\nThe model cannot be applied.')
        else:
            X = X[self.features]
            
        is_correct = X.dtypes.apply(lambda x: x.kind in {'i', 'f'}).all()
        if not is_correct:
            sys.exit(f'Error: The following columns are not numeric: {X.select_dtypes(exclude=["number"]).columns.tolist()}.\nThe model cannot be applied.')

        is_nan = np.any(X.isna())
        if is_nan:
            nan_indices = X.index[X.isna().any(axis=1)].to_list()
            X = X.dropna()
            print(f'Warning: Samples containing missing values (NaNs) ​​were removed: {nan_indices}')
            if len(X) == 0:
                sys.exit(f'Error: All samples contained missing values (NaNs) and were removed.\nThe model cannot be applied.')

        return X


    def z_normalization(self, X_raw):
        X = pd.DataFrame(index=X_raw.index)
        zscaler = self.zscaler
        for f in X_raw.columns:
            if f in zscaler['features'].values:
                m = zscaler[zscaler['features'] == f]['means'].values[0]
                s = zscaler[zscaler['features'] == f]['stds'].values[0]
                X[f] = (X_raw[f] - m) / s
            else:
                X[f] = X_raw[f]
        X = X[self.features]
        return X
