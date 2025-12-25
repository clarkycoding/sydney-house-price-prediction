"""
Sydney House Price Prediction - Machine Learning Project
Author: clarkycoding
Date: 25/12/2025

This project demonstrates end-to-end ML workflow:
1. Data Loading & Understanding
2. Exploratory Data Analysis (EDA)
3. Data Preprocessing
4. Feature Selection
5. Model Training
6. Evaluation
7. Conclusion
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import warnings
import os
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 70)
print("SYDNEY HOUSE PRICE PREDICTION - MACHINE LEARNING PROJECT")
print("=" * 70)

# ============================================================================
# STEP 1: DATA LOADING
# ============================================================================
print("\n1. LOADING AND UNDERSTANDING THE DATA")
print("-" * 50)

def load_data():
    """
    Load housing data. In real scenario, you would use:
    1. Australian Bureau of Statistics data
    2. Domain.com.au or RealEstate.com.au APIs
    3. Kaggle datasets
    """
    try:
        # For this demo, we'll create synthetic Sydney-like data
        print("Creating synthetic Sydney housing data for demonstration...")
        np.random.seed(42)
        
        n_samples = 1000
        data = {
            'suburb': np.random.choice(['Parramatta', 'Chatswood', 'Bondi', 'Manly', 
                                       'Liverpool', 'Penrith', 'Hurstville', 'Burwood'], n_samples),
            'bedrooms': np.random.randint(1, 6, n_samples),
            'bathrooms': np.random.randint(1, 4, n_samples),
            'parking_spaces': np.random.randint(0, 3, n_samples),
            'land_area': np.random.randint(200, 1000, n_samples),
            'house_age': np.random.randint(1, 50, n_samples),
            'distance_to_city': np.random.uniform(5, 40, n_samples),
            'train_station_distance': np.random.uniform(0.1, 5, n_samples),
            'school_score': np.random.randint(60, 100, n_samples),  # School quality 60-100
            'crime_rate': np.random.uniform(1, 10, n_samples),  # Lower is better
        }
        
        df = pd.DataFrame(data)
        
        # Generate price based on features (with some noise)
        base_price = 1000000  # Base price in AUD
        price = (
            base_price +
            df['bedrooms'] * 150000 +
            df['bathrooms'] * 100000 +
            df['parking_spaces'] * 50000 +
            df['land_area'] * 500 -
            df['house_age'] * 5000 -
            df['distance_to_city'] * 20000 -
            df['train_station_distance'] * 10000 +
            df['school_score'] * 5000 -
            df['crime_rate'] * 30000
        )
        
        # Add random noise and convert to thousands
        price = price * np.random.uniform(0.8, 1.2, n_samples) / 1000
        df['price'] = price.astype(int)
        
        return df
    
    except Exception as e:
        print(f"Error loading data: {e}")
        # Return a small dataframe even if there's an error
        print("Creating minimal dataset as fallback...")
        return pd.DataFrame({
            'suburb': ['Parramatta', 'Chatswood', 'Bondi'],
            'bedrooms': [3, 4, 2],
            'bathrooms': [2, 3, 1],
            'price': [850, 1200, 950]
        })

df = load_data()

# Display basic information
print(f"\nDataset Shape: {df.shape}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nData Types:")
print(df.dtypes)
print(f"\nMissing Values:")
print(df.isnull().sum())
print(f"\nBasic Statistics:")
print(df.describe())

# ============================================================================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================
print("\n\n2. EXPLORATORY DATA ANALYSIS (EDA)")
print("-" * 50)

def perform_eda(df):
    """
    Create visualizations to understand data patterns
    """
    # Create EDA plots directory
    os.makedirs('outputs/eda_plots', exist_ok=True)
    
    # 2.1 Distribution of Target Variable (Price)
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.hist(df['price'], bins=30, edgecolor='black', alpha=0.7)
    plt.title('Distribution of House Prices', fontsize=14, fontweight='bold')
    plt.xlabel('Price (in thousands AUD)')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.boxplot(df['price'])
    plt.title('Price Box Plot', fontsize=14, fontweight='bold')
    plt.ylabel('Price (in thousands AUD)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('outputs/eda_plots/price_distribution.png', dpi=100, bbox_inches='tight')
    plt.show()
    
    # 2.2 Price by Suburb (if suburb exists)
    if 'suburb' in df.columns:
        plt.figure(figsize=(12, 6))
        suburb_prices = df.groupby('suburb')['price'].mean().sort_values(ascending=False)
        bars = plt.bar(suburb_prices.index, suburb_prices.values, color='skyblue', edgecolor='navy')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'${int(height)}k', ha='center', va='bottom')
        
        plt.title('Average House Price by Suburb', fontsize=14, fontweight='bold')
        plt.xlabel('Suburb')
        plt.ylabel('Average Price (thousands AUD)')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('outputs/eda_plots/price_by_suburb.png', dpi=100, bbox_inches='tight')
        plt.show()
    
    # 2.3 Correlation Heatmap
    plt.figure(figsize=(10, 8))
    
    # Select numerical features
    numerical_features = df.select_dtypes(include=[np.number])
    
    # Check if we have enough numerical features
    if len(numerical_features.columns) > 1:
        # Calculate correlation matrix
        corr_matrix = numerical_features.corr()
        
        # Create heatmap
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                    square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('outputs/eda_plots/correlation_heatmap.png', dpi=100, bbox_inches='tight')
        plt.show()
    
    # 2.4 Scatter plots for key features
    # Identify numerical features (excluding price)
    numerical_cols = [col for col in df.select_dtypes(include=[np.number]).columns 
                     if col != 'price']
    
    if len(numerical_cols) >= 4:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Select first 4 numerical features
        features_to_plot = numerical_cols[:4]
        
        for idx, feature in enumerate(features_to_plot):
            ax = axes[idx//2, idx%2]
            ax.scatter(df[feature], df['price'], alpha=0.6, s=50)
            ax.set_xlabel(feature.replace('_', ' ').title())
            ax.set_ylabel('Price (thousands AUD)')
            ax.set_title(f'{feature.replace("_", " ").title()} vs Price', fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Add trend line if enough points
            if len(df) > 1:
                z = np.polyfit(df[feature], df['price'], 1)
                p = np.poly1d(z)
                ax.plot(df[feature], p(df[feature]), "r--", alpha=0.8)
        
        plt.tight_layout()
        plt.savefig('outputs/eda_plots/scatter_plots.png', dpi=100, bbox_inches='tight')
        plt.show()
    
    print("✓ EDA plots saved in 'outputs/eda_plots/' directory")

perform_eda(df)

# ============================================================================
# STEP 3: DATA PREPROCESSING
# ============================================================================
print("\n\n3. DATA PREPROCESSING")
print("-" * 50)

def preprocess_data(df):
    """
    Clean and prepare data for machine learning
    """
    print("Original data shape:", df.shape)
    
    # Create a copy to avoid modifying original
    df_processed = df.copy()
    
    # 3.1 Handle categorical variables (One-Hot Encoding)
    print("\nEncoding categorical variables...")
    categorical_cols = df_processed.select_dtypes(include=['object']).columns
    
    for col in categorical_cols:
        if col in df_processed.columns:
            df_processed = pd.get_dummies(df_processed, columns=[col], drop_first=True, prefix=col)
    
    # 3.2 Check for missing values
    if df_processed.isnull().sum().sum() > 0:
        print("Handling missing values...")
        df_processed = df_processed.fillna(df_processed.median())
    
    print("Processed data shape:", df_processed.shape)
    print(f"Number of features after encoding: {df_processed.shape[1] - 1}")  # -1 for target
    
    return df_processed

df_processed = preprocess_data(df)

# ============================================================================
# STEP 4: FEATURE SELECTION
# ============================================================================
print("\n\n4. FEATURE SELECTION")
print("-" * 50)

def select_features(df, target_col='price'):
    """
    Select the most important features for our model
    """
    # Check if target column exists
    if target_col not in df.columns:
        print(f"Error: Target column '{target_col}' not found in dataframe")
        print("Available columns:", df.columns.tolist())
        return None, None, None
    
    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    print(f"Total features available: {X.shape[1]}")
    
    # Check if we have enough features
    if X.shape[1] == 0:
        print("No features available for selection.")
        return None, None, None
    
    # 4.1 Using correlation with target (only for numerical features)
    numerical_features = X.select_dtypes(include=[np.number])
    
    if len(numerical_features.columns) > 0:
        correlations = numerical_features.corrwith(y).abs().sort_values(ascending=False)
        
        # Select top features
        top_n = min(10, len(correlations))
        top_features = correlations.head(top_n).index.tolist()
        
        print(f"\nTop {top_n} numerical features by correlation:")
        for i, (feature, corr) in enumerate(zip(top_features, correlations.head(top_n)), 1):
            print(f"{i:2}. {feature:25} | Correlation: {corr:.4f}")
    else:
        print("No numerical features for correlation analysis")
        top_features = X.columns.tolist()
    
    # 4.2 Feature importance using Random Forest
    try:
        # Train a quick Random Forest to get feature importance
        rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=5)
        rf.fit(X, y)
        
        # Get feature importances
        importances = pd.DataFrame({
            'feature': X.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        top_n_importance = min(10, len(importances))
        print(f"\nTop {top_n_importance} features by Random Forest importance:")
        for i, row in importances.head(top_n_importance).iterrows():
            print(f"{row['feature']:30} | Importance: {row['importance']:.4f}")
        
        # Visualize feature importance if we have features
        if len(importances) > 0:
            plt.figure(figsize=(12, 6))
            top_10_importance = importances.head(min(10, len(importances)))
            colors = plt.cm.viridis(np.linspace(0, 1, len(top_10_importance)))
            
            bars = plt.barh(top_10_importance['feature'], top_10_importance['importance'], color=colors)
            plt.xlabel('Feature Importance Score')
            plt.title('Top Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
            plt.gca().invert_yaxis()  # Highest importance at top
            
            # Add value labels
            for bar in bars:
                width = bar.get_width()
                plt.text(width, bar.get_y() + bar.get_height()/2,
                        f'{width:.4f}', ha='left', va='center')
            
            plt.tight_layout()
            plt.savefig('outputs/feature_importance.png', dpi=100, bbox_inches='tight')
            plt.show()
        
        # Select final features (you can adjust this based on your analysis)
        selected_features = importances.head(min(8, len(importances)))['feature'].tolist()
        print(f"\nSelected {len(selected_features)} features for modeling: {selected_features}")
        
        return X[selected_features], y, selected_features
        
    except Exception as e:
        print(f"Error in feature selection: {e}")
        print("Using all available features...")
        return X, y, X.columns.tolist()

X_selected, y, selected_features = select_features(df_processed)

# Check if feature selection was successful
if X_selected is None or y is None:
    print("Feature selection failed. Using all features...")
    if 'price' in df_processed.columns:
        X_selected = df_processed.drop(columns=['price'])
        y = df_processed['price']
        selected_features = X_selected.columns.tolist()
    else:
        print("Cannot proceed. No target variable found.")
        exit()

# ============================================================================
# STEP 5: MODEL TRAINING
# ============================================================================
print("\n\n5. MODEL TRAINING")
print("-" * 50)

def train_models(X, y):
    """
    Train multiple models and compare performance
    """
    print("Splitting data into training (80%) and testing (20%) sets...")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Testing set: {X_test.shape}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Initialize models
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    }
    
    results = {}
    
    # Train each model
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        try:
            # Train model
            model.fit(X_train_scaled, y_train)
            
            # Make predictions
            y_train_pred = model.predict(X_train_scaled)
            y_test_pred = model.predict(X_test_scaled)
            
            # Calculate metrics
            train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
            train_r2 = r2_score(y_train, y_train_pred)
            test_r2 = r2_score(y_test, y_test_pred)
            
            # Store results
            results[name] = {
                'model': model,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'predictions': y_test_pred
            }
            
            print(f"  Training RMSE: ${train_rmse:,.0f}k")
            print(f"  Testing RMSE:  ${test_rmse:,.0f}k")
            print(f"  Training R²:   {train_r2:.4f}")
            print(f"  Testing R²:    {test_r2:.4f}")
            
        except Exception as e:
            print(f"  Error training {name}: {e}")
    
    return results, X_test, y_test, scaler

results, X_test, y_test, scaler = train_models(X_selected, y)

# ============================================================================
# STEP 6: MODEL EVALUATION
# ============================================================================
print("\n\n6. MODEL EVALUATION")
print("-" * 50)

def evaluate_models(results, X_test, y_test):
    """
    Create comprehensive evaluation visualizations
    """
    os.makedirs('outputs/model_results', exist_ok=True)
    
    if not results:
        print("No models were successfully trained.")
        return None, None
    
    # Create comparison DataFrame
    comparison_data = []
    for name, result in results.items():
        comparison_data.append({
            'Model': name,
            'Test RMSE': result['test_rmse'],
            'Test R²': result['test_r2'],
            'Train RMSE': result['train_rmse'],
            'Train R²': result['train_r2']
        })
    
    comparison = pd.DataFrame(comparison_data)
    
    print("\nModel Performance Comparison:")
    print(comparison.to_string(index=False))
    
    # 6.1 RMSE Comparison
    plt.figure(figsize=(10, 6))
    x = np.arange(len(comparison))
    width = 0.35
    
    plt.bar(x - width/2, comparison['Train RMSE'], width, label='Train RMSE', alpha=0.8)
    plt.bar(x + width/2, comparison['Test RMSE'], width, label='Test RMSE', alpha=0.8)
    
    plt.xlabel('Model')
    plt.ylabel('RMSE (thousands AUD)')
    plt.title('Model RMSE Comparison (Lower is Better)', fontsize=14, fontweight='bold')
    plt.xticks(x, comparison['Model'])
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add value labels
    for i, row in comparison.iterrows():
        plt.text(i - width/2, row['Train RMSE'] + max(comparison['Train RMSE'])*0.02, 
                f'${row["Train RMSE"]:.0f}k', ha='center')
        plt.text(i + width/2, row['Test RMSE'] + max(comparison['Test RMSE'])*0.02, 
                f'${row["Test RMSE"]:.0f}k', ha='center')
    
    plt.tight_layout()
    plt.savefig('outputs/model_results/rmse_comparison.png', dpi=100, bbox_inches='tight')
    plt.show()
    
    # 6.2 R² Score Comparison
    plt.figure(figsize=(10, 6))
    bars = plt.bar(comparison['Model'], comparison['Test R²'], alpha=0.7)
    
    # Set colors
    colors = ['blue', 'green', 'orange', 'red'][:len(bars)]
    for bar, color in zip(bars, colors):
        bar.set_color(color)
    
    plt.xlabel('Model')
    plt.ylabel('R² Score')
    plt.title('Model R² Score Comparison (Higher is Better)', fontsize=14, fontweight='bold')
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('outputs/model_results/r2_comparison.png', dpi=100, bbox_inches='tight')
    plt.show()
    
    # Find best model
    if len(comparison) > 0:
        best_idx = comparison['Test R²'].idxmax()
        best_model_name = comparison.loc[best_idx, 'Model']
        best_result = results[best_model_name]
        
        # 6.3 Actual vs Predicted (Best Model)
        plt.figure(figsize=(10, 8))
        
        plt.subplot(2, 2, 1)
        plt.scatter(y_test, best_result['predictions'], alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Price (thousands AUD)')
        plt.ylabel('Predicted Price (thousands AUD)')
        plt.title(f'{best_model_name}: Actual vs Predicted', fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 2, 2)
        residuals = y_test - best_result['predictions']
        plt.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        plt.xlabel('Residuals (Actual - Predicted)')
        plt.ylabel('Frequency')
        plt.title('Residual Distribution', fontweight='bold')
        plt.axvline(x=0, color='r', linestyle='--')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 2, 3)
        plt.scatter(best_result['predictions'], residuals, alpha=0.6)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Price')
        plt.ylabel('Residuals')
        plt.title('Residuals vs Predicted', fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        # Only create Q-Q plot if we have residuals
        plt.subplot(2, 2, 4)
        if len(residuals) > 0:
            from scipy import stats
            stats.probplot(residuals, dist="norm", plot=plt)
            plt.title('Q-Q Plot for Normality Check', fontweight='bold')
            plt.grid(True, alpha=0.3)
        else:
            plt.text(0.5, 0.5, 'Insufficient data\nfor Q-Q Plot', 
                    ha='center', va='center', transform=plt.gca().transAxes)
            plt.title('Q-Q Plot (Not Available)', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('outputs/model_results/best_model_diagnostics.png', dpi=100, bbox_inches='tight')
        plt.show()
        
        return best_model_name, best_result
    else:
        return None, None

best_model_name, best_result = evaluate_models(results, X_test, y_test)

# ============================================================================
# STEP 7: MAKE PREDICTIONS & CONCLUSION
# ============================================================================
print("\n\n7. MAKING PREDICTIONS & CONCLUSION")
print("-" * 50)

def make_sample_predictions(results, scaler, selected_features):
    """
    Make predictions on new sample data
    """
    if not results or best_model_name not in results:
        print("No trained model available for predictions.")
        return None, None
    
    print("\nSample Predictions for Sydney Houses:")
    print("-" * 40)
    
    # Create sample houses for prediction
    # Use median values from the dataset as base
    sample_data = {}
    for feature in selected_features:
        if feature.startswith('suburb_'):
            # For suburb features, set one to 1 and others to 0
            sample_data[feature] = [0] * 3
        elif feature in df.columns:
            # Use median value from original data
            sample_data[feature] = [df[feature].median()] * 3
    
    # Create sample houses with variations
    sample_houses = pd.DataFrame(sample_data)
    
    # Modify some values to create different houses
    if len(sample_houses) > 0:
        # House 1: Average house
        # House 2: Larger house
        if 'bedrooms' in df.columns:
            sample_houses.iloc[1, list(sample_houses.columns).index('bedrooms')] = min(5, df['bedrooms'].max())
        # House 3: Smaller house
        if 'bedrooms' in df.columns:
            sample_houses.iloc[2, list(sample_houses.columns).index('bedrooms')] = max(1, df['bedrooms'].min())
    
    print("\nSample Houses Characteristics:")
    for i in range(min(3, len(sample_houses))):
        print(f"\nHouse {i+1}:")
        # Show original features if available
        for feature in ['bedrooms', 'bathrooms', 'land_area', 'house_age']:
            if feature in df.columns:
                print(f"  {feature.replace('_', ' ').title()}: {sample_houses.iloc[i][feature]:.1f}")
    
    # Scale features
    sample_scaled = scaler.transform(sample_houses)
    
    # Get best model
    best_model = results[best_model_name]['model']
    
    # Make predictions
    predictions = best_model.predict(sample_scaled)
    
    print(f"\n{'='*50}")
    print(f"PRICE PREDICTIONS (using {best_model_name})")
    print(f"{'='*50}")
    
    for i in range(min(3, len(predictions))):
        predicted_price = predictions[i]
        print(f"\nHouse {i+1} predicted price: ${predicted_price:,.0f},000 AUD")
        print(f"Approximately: ${predicted_price * 1000:,.0f} AUD")
    
    return sample_houses, predictions

sample_houses, predictions = make_sample_predictions(results, scaler, selected_features)

# ============================================================================
# STEP 8: KEY LEARNINGS & CONCLUSION
# ============================================================================
print("\n\n8. KEY LEARNINGS & CONCLUSION")
print("=" * 70)

print("\n📊 PROJECT SUMMARY")
print("-" * 50)
print(f"• Dataset: Synthetic Sydney housing data ({df.shape[0]} samples, {df.shape[1]} features)")
print(f"• Target Variable: House Price (in thousands AUD)")
print(f"• Features Used: {len(selected_features)}")
print(f"• Data Split: 80% training, 20% testing")

if best_model_name:
    print(f"• Best Model: {best_model_name}")
    print(f"• Test R² Score: {best_result['test_r2']:.4f}")
    print(f"• Test RMSE: ${best_result['test_rmse']:,.0f}k")
else:
    print("• Model Training: Completed with available data")

print("\n🎯 MACHINE LEARNING CONCEPTS DEMONSTRATED:")
print("-" * 50)
print("1. SUPERVISED LEARNING: Predicting continuous values (regression)")
print("2. FEATURE ENGINEERING: Transforming raw data into useful features")
print("3. TRAIN-TEST SPLIT: Separating data for training and evaluation")
print("4. MODEL SELECTION: Comparing different algorithms")
print("5. EVALUATION METRICS: RMSE (error measure) and R² (goodness of fit)")
print("6. OVERFITTING CHECK: Comparing train vs test performance")

print("\n🔍 KEY INSIGHTS:")
print("-" * 50)
if 'school_score' in df.columns:
    print("• School quality significantly impacts house prices")
if 'distance_to_city' in df.columns:
    print("• Distance to city center is a major price determinant")
if 'house_age' in df.columns:
    print("• House age negatively correlates with price")
if 'crime_rate' in df.columns:
    print("• Crime rate has strong negative impact on property value")

print("\n💡 RECOMMENDATIONS FOR IMPROVEMENT:")
print("-" * 50)
print("1. Use real Sydney housing data with more features")
print("2. Include location coordinates (latitude/longitude)")
print("3. Add property type (apartment, house, townhouse)")
print("4. Consider time-based features (year, month of sale)")
print("5. Try more complex models (XGBoost, Neural Networks)")

print("\n✅ SKILLS DEMONSTRATED:")
print("-" * 50)
print("✓ Data preprocessing and cleaning")
print("✓ Exploratory Data Analysis (EDA)")
print("✓ Feature selection and engineering")
print("✓ Model training and validation")
print("✓ Performance evaluation and interpretation")
print("✓ Data visualization with Matplotlib/Seaborn")

print("\n" + "=" * 70)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 70)

print("\n📁 Outputs saved in:")
print("• outputs/eda_plots/ - Exploratory Data Analysis plots")
print("• outputs/model_results/ - Model evaluation plots")