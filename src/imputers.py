from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer


class VoicemailMessagesImputer(BaseEstimator, TransformerMixin):
    '''
    Imputes missing values in the Voicemail_Messages column using the mean or 
    median of the non-missing observations.
    '''
    
    def __init__(self, strategy='mean'):
        self.strategy = strategy

    def fit(self, X, y=None):
        self.imputer_ = SimpleImputer(strategy=self.strategy)

        self.imputer_.fit(X[['Voicemail_Messages']])

        return self

    def transform(self, X):
        X = X.copy()

        X['Voicemail_Messages'] = self.imputer_.transform(
            X[['Voicemail_Messages']]
        ).ravel()

        return X
    

class InternationalPlanImputer(BaseEstimator, TransformerMixin):
    """
    Imputes missing values in the "Intl_Plan" column based on the "Intl_Minutes" and "Intl_Calls" columns.
    """
    
    def fit(self,X,y = None):
        self.imputer_ = SimpleImputer(
            strategy='constant',
            fill_value='unknown'
        )

        self.imputer_.fit(X[['Intl_Plan']])

        return self
    
    def transform(self,X):
        X = X.copy()

        X['Intl_Plan'] = self.imputer_.transform(
            X[['Intl_Plan']]
        ).ravel()

        return X
    
class MinuteImputer(BaseEstimator, TransformerMixin):
    '''
    Imputes the minutes based on the linear relationship between minutes and charges.
    
    '''
    
    def fit(self, X, y=None):

        self.time_spans = ["Day", "Eve", "Night", "Intl"]
        self.lin_models = {}

        for time in self.time_spans:
            charge_field = f"{time}_Charge"
            minutes_field = f"{time}_Minutes"

            # Select rows where both variables are available
            train_data = X.dropna(subset=[charge_field, minutes_field])

            X_train = train_data[[charge_field]]
            y_train = train_data[minutes_field]

            # Train a separate regression model
            model = LinearRegression()
            model.fit(X_train, y_train)

            self.lin_models[time] = model

        return self

    def transform(self, X):

        X = X.copy()

        for time in self.time_spans:
            charge_field = f"{time}_Charge"
            minutes_field = f"{time}_Minutes"

            # Identify missing minutes
            missing = X[minutes_field].isna()

            # Predict missing minutes using available charges
            X_missing = X.loc[missing, [charge_field]]

            if not X_missing.empty:
                X.loc[missing, minutes_field] = (
                    self.lin_models[time].predict(X_missing)
                )

        return X
    
class ChargeImputer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        self.time_spans = ["Day", "Eve", "Night", "Intl"]
        self.lin_models = {}

        for time in self.time_spans:
            charge_field = f"{time}_Charge"
            minutes_field = f"{time}_Minutes"

            # Select rows where both variables are available
            train_data = X.dropna(subset=[charge_field, minutes_field])

            X_train = train_data[[minutes_field]]
            y_train = train_data[charge_field]

            # Train a separate regression model
            model = LinearRegression()
            model.fit(X_train, y_train)

            self.lin_models[time] = model
        return self

    def transform(self, X):
        X = X.copy()

        for time in self.time_spans:
            charge_field = f"{time}_Charge"
            minutes_field = f"{time}_Minutes"

            # Identify missing charges
            missing = X[charge_field].isna()

            # Predict missing charges
            X_missing = X.loc[missing, [minutes_field]]

            if not X_missing.empty:
                X.loc[missing, charge_field] = self.lin_models[time].predict(X_missing)
        return X
    
class CallImputer(BaseEstimator, TransformerMixin):
    '''
    As seen in analysis.ipynb we cannot use a more sophisticated imputation method such as 
    knn or linear regression. Since the qq-plot shows an approximate normal distribution,
    we can use the mean as an imputation method
    '''
    
    def fit(self, X, y=None):
        self.time_spans = ["Day", "Eve", "Night", "Intl"]
        self.imputers = {}

        for time in self.time_spans:
            call_field = [f"{time}_Calls"]

            imputer = SimpleImputer(strategy='mean')
            imputer.fit(X[call_field])

            self.imputers[time] = imputer

        return self

    def transform(self, X):   
        X = X.copy()

        for time in self.time_spans:
            call_field = [f"{time}_Calls"]

            X.loc[:, call_field] = self.imputers[time].transform(X[call_field])

        return X
    

class MasterImputer(BaseEstimator, TransformerMixin):
    def __init__(self, voicemail_strategy='mean'):
        self.voicemail_strategy = voicemail_strategy

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = VoicemailMessagesImputer(strategy=self.voicemail_strategy).fit_transform(X)
        X = InternationalPlanImputer().fit_transform(X)
        X = ChargeImputer().fit_transform(X)
        X = MinuteImputer().fit_transform(X)
        X = CallImputer().fit_transform(X)
        return X