# Dataset and Preprocessing Methodology

## 1. Dataset Description

The project uses the FIFA 23 Complete Player Dataset obtained from Kaggle. The dataset contains football player information, including player attributes, physical characteristics, market values, wages and FIFA overall ratings.

The target variable selected for this project is `overall`, which represents the FIFA player overall rating.

## 2. Data Cleaning

The dataset was cleaned before model development. The cleaning process included:

- Removing duplicate records.
- Removing records with missing essential player information.
- Checking and converting relevant columns into appropriate data types.
- Checking that overall ratings were within the expected range of 0 to 100.

## 3. Feature Selection

Twelve input features were selected:

- Age
- Potential
- Market value
- Wage
- Pace
- Shooting
- Passing
- Dribbling
- Defending
- Physical attributes
- Height
- Weight

The target variable `overall` was excluded from the input features.

## 4. Data Preprocessing

The dataset was divided into training and testing subsets using GroupShuffleSplit, with 80% allocated to training and 20% to testing.

Player IDs were used as grouping identifiers to prevent records for the same player from appearing in both subsets.

Median imputation and standardisation were applied to the input features. The preprocessing pipeline was fitted using the training data and then applied to the testing data.

## 5. Dataset Split

The resulting dataset contained:

- Total usable records: 161,583
- Training records: 129,286
- Testing records: 32,297
- Training unique players: 39,759
- Testing unique players: 9,940

No player IDs were shared between the training and testing subsets.