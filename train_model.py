import sqlite3
import pandas as pd
import numpy as np
import joblib
from logger_config import setup_logger
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, r2_score, mean_absolute_error

logger = setup_logger(__name__)

# Connect and load SQL database
DATABASE_NAME = 'cmapss.db'
TABLE_NAME = 'train_fd001_w_rul'
MODEL_FILENAME = 'random_forest_baseline.pkl'

def train_model_w_kfold_evaluation(n_splits):
    try: 
        # Connect SQL database
        logger.info(f"Connect to database: {DATABASE_NAME}")
        conn = sqlite3.connect(DATABASE_NAME)

        # Select and retrieve dataset from SQL 
        logger.info(f"Loading data from *{TABLE_NAME}*")
        df = pd.read_sql(f"SELECT * FROM {TABLE_NAME}", conn)

        if df.empty:
            logger.warning("The database table is empty! Exiting pipeline.\nPLEASE check ***calculate_rul***.py.")
            return

        logger.info(f"Successfully loaded {len(df):,} rows from {TABLE_NAME}.")

        # 1. Define features X and target y 
        # only op_settings and sensors are considered
        logger.info("="*100)
        drop_cols = ['unit_number','cycle','rul']
        feature_cols = [col for col in df.columns if col not in drop_cols]
        
        X = df[feature_cols]
        y = df['rul']
        groups = df['unit_number']
        
        logger.info("Define variables to train model")
        logger.info("Total feature used: %d", len(feature_cols))
        logger.info("Feature columns: %s", feature_cols)
        logger.info("Target column: ['rul']")
        logger.info("Target 'rul' sample preview (first 5 rows):\n%s", y.head().to_string())

        # 2. Run GroupKFold Cross Validation)
        logger.info(f"Running {n_splits}-Fold GroupKFold Cross Validation")
        gkf = GroupKFold(n_splits=n_splits)

        overall_rmse, overall_r2 = [], []
        crit_rmse, crit_r2 = [], []
        crit_mae = []

        for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]     

            # 3. Train model
            logger.info("="*100)
            logger.info("Training Random Forest Regressor")
            model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            model.fit(X_train, y_train)
            preds = model.predict(X_val)

            # 3A. Overall Metrics (All validation data)
            fold_overall_rmse = root_mean_squared_error(y_val, preds)
            fold_overall_r2 = r2_score(y_val, preds)
            overall_rmse.append(fold_overall_rmse)
            overall_r2.append(fold_overall_r2)

            # 3B. Critical Degradation Zone Metrics (True RUL <= 125)
            crit_mask = y_val <= 125
            if crit_mask.sum() > 0:
                y_val_crit = y_val[crit_mask]
                preds_crit = preds[crit_mask]

                fold_crit_rmse = root_mean_squared_error(y_val_crit, preds_crit)
                fold_crit_mae = mean_absolute_error(y_val_crit, preds_crit)
                fold_crit_r2 = r2_score(y_val_crit, preds_crit)

                crit_rmse.append(fold_crit_rmse)
                crit_mae.append(fold_crit_mae)
                crit_r2.append(fold_overall_r2)

                logger.info(f"Fold {fold+1} | Critical RSME: {fold_crit_rmse:.4f} | Critical R2: {fold_crit_r2:.4f}")

        # 4. Log Cross Validation Summary Results
        logger.info("="*100)
        logger.info(f"Cross Validation Summary ({n_splits}-Fold)")
        logger.info(f"Overall     -> Avg RMSE: {np.mean(overall_rmse):.4f} | Avg R2: {np.mean(overall_r2):.4f}")
        logger.info(f"Critical ZN -> Avg RMSE: {np.mean(crit_rmse):.4f} | Avg MAE: {np.mean(crit_mae):.4f} | Avg R2: {np.mean(crit_r2):.4f}")
        logger.info("="*100)

        # 5. Train Final Model on All data for deployment / test set evaluation 
        logger.info("Training final production model on entire training dataset")
        final_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        final_model.fit(X,y)

        # 6. Extract and log top feature importances
        importances = final_model.feature_importances_
        feature_names = X.columns

        feature_importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values(by='Importance', ascending=False)

        logger.info("="*100)
        logger.info("Top 10 Most Important Features:\n%s", feature_importance_df.head(10).to_string())

        # 7. Save model artifact
        logger.info("="*100)
        logger.info(f"Saving model artifact to {MODEL_FILENAME}")
        # Load trained model easily 
        joblib.dump(final_model, MODEL_FILENAME) 
        logger.info("Model saved successfully!")

    except Exception as e:
        logger.error(f"Training pipeline failed due to an error: {e}")
        
    finally:
        if conn:
            conn.close()
            logger.info("Database connection closed safely.")

    logger.info("="*100)



if __name__ == '__main__':
    train_model_w_kfold_evaluation(n_splits=10)
