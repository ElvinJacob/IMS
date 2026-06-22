import pandas as pd
import numpy as np

class DemandFeaturePipeline:
    def __init__(self):
        self.feature_cols = ['day_of_week', 'is_weekend', 'rolling_mean_3', 'rolling_mean_7', 'shift_window_numeric']
        
    def build_features(self, df_aggregated, is_training=True):
        df = df_aggregated.copy()
        df['date'] = pd.to_datetime(df['date'])
        
        df_list = []
        groups = df.groupby(['item_code', 'item_name', 'shift_window'])
        all_dates = pd.date_range(start=df['date'].min(), end=df['date'].max(), freq='D')
        
        for (item_code, item_name, shift_window), group in groups:
            # Reindex to fill sales gaps with 0
            group_sorted = group.set_index('date').sort_index()
            group_reindexed = group_sorted.reindex(all_dates)
            group_reindexed['item_code'] = item_code
            group_reindexed['item_name'] = item_name
            group_reindexed['shift_window'] = shift_window
            group_reindexed['total_quantity'] = group_reindexed['total_quantity'].fillna(0.0)
            
            # Lag rolling features by 1 to prevent leakage
            group_reindexed['rolling_mean_3'] = group_reindexed['total_quantity'].shift(1).rolling(window=3, min_periods=1).mean()
            group_reindexed['rolling_mean_7'] = group_reindexed['total_quantity'].shift(1).rolling(window=7, min_periods=1).mean()
            
            group_reindexed['rolling_mean_3'] = group_reindexed['rolling_mean_3'].fillna(0.0)
            group_reindexed['rolling_mean_7'] = group_reindexed['rolling_mean_7'].fillna(0.0)
            
            group_reindexed = group_reindexed.reset_index().rename(columns={'index': 'date'})
            df_list.append(group_reindexed)
            
        if not df_list:
            return pd.DataFrame()
            
        df_features = pd.concat(df_list, ignore_index=True)
        
        df_features['day_of_week'] = df_features['date'].dt.dayofweek
        df_features['is_weekend'] = df_features['date'].dt.dayofweek.isin([5, 6]).astype(int)
        df_features['shift_window_numeric'] = df_features['shift_window'].apply(lambda x: 1 if x == 'Lunch' else 0)
        
        return df_features
