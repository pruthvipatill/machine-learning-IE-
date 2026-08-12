import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import streamlit as st


st.set_page_config(
    page_title="AI Personal Nutritionist", layout="wide"
)

st.title(" AI Personalized Nutrition & Meal Recommender")
st.write(
    "Calculate your daily nutritional targets and get tailored meal recommendations based on your unique body profile and fitness goals."
)
st.markdown("---")


@st.cache_data
def load_and_prep_data():
    df = pd.read_csv("food_data.csv")

    
    df.drop(
        columns=[col for col in df.columns if "Unnamed" in col],
        inplace=True,
        errors="ignore",
    )
    df.columns = df.columns.str.strip()
    df.fillna(0, inplace=True)
    df.drop_duplicates(subset=["food"], inplace=True)

    feature_cols = [
        "Caloric Value",
        "Protein",
        "Carbohydrates",
        "Fat",
        "Nutrition Density",
    ]

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[feature_cols])

    
    nn_model = NearestNeighbors(
        n_neighbors=5, metric="euclidean", algorithm="brute"
    )
    nn_model.fit(scaled_features)

    return df, scaler, nn_model, feature_cols


df, scaler, nn_model, feature_cols = load_and_prep_data()


st.sidebar.header(" Your Health Profile")

gender = st.sidebar.radio("Gender", ["Male", "Female"])
age = st.sidebar.number_input("Age (years)", min_value=12, max_value=100, value=25)
height_cms = st.sidebar.number_input(
    "Height (cm)", min_value=100, max_value=230, value=175
)
weight_kg = st.sidebar.number_input(
    "Weight (kg)", min_value=30, max_value=200, value=70
)

activity_level = st.sidebar.selectbox(
    "Activity Level",
    options=[
        "sedentary",
        "lightly_active",
        "moderately_active",
        "very_active",
    ],
    format_func=lambda x: x.replace("_", " ").title(),
)

goal = st.sidebar.selectbox(
    "Fitness Goal",
    options=["weight_loss", "maintenance", "muscle_gain"],
    format_func=lambda x: x.replace("_", " ").title(),
)

submit_button = st.sidebar.button("⚡ Get Recommendations", use_container_width=True)


if submit_button or "calculated" not in st.session_state:
    st.session_state["calculated"] = True

    # 1. BMR Calculation (Mifflin-St Jeor)
    if gender.lower() == "male":
        bmr = 10 * weight_kg + 6.25 * height_cms - 5 * age + 5
    else:
        bmr = 10 * weight_kg + 6.25 * height_cms - 5 * age - 161

    # 2. Activity Multipliers
    activity_multipliers = {
        "sedentary": 1.2,
        "lightly_active": 1.375,
        "moderately_active": 1.55,
        "very_active": 1.725,
    }
    tdee = bmr * activity_multipliers.get(activity_level, 1.2)

    # 3. Goal Adjustment
    if goal == "weight_loss":
        target_calories = tdee - 500
    elif goal == "muscle_gain":
        target_calories = tdee + 300
    else:
        target_calories = tdee

    # Targets per meal (assuming 3 main meals)
    meal_cal = target_calories / 3
    meal_prot = ((target_calories * 0.30) / 4) / 3
    meal_carb = ((target_calories * 0.40) / 4) / 3
    meal_fat = ((target_calories * 0.30) / 9) / 3
    meal_dens = df["Nutrition Density"].quantile(0.75)

    # Display Metrics in Top Dashboard
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Daily Calorie Target", f"{round(target_calories)} kcal")
    col2.metric("Target Meal Calories", f"{round(meal_cal)} kcal")
    col3.metric("Target Meal Protein", f"{round(meal_prot, 1)} g")
    col4.metric("Target Meal Carbs", f"{round(meal_carb, 1)} g")

    st.markdown("---")

    # Predict Nearest Food Recommendations using Scaled Euclidean Distance
    raw_target = pd.DataFrame(
        [[meal_cal, meal_prot, meal_carb, meal_fat, meal_dens]],
        columns=feature_cols,
    )
    scaled_target = scaler.transform(raw_target)

    distances, indices = nn_model.kneighbors(scaled_target)

    results = df.iloc[indices[0]][
        [
            "food",
            "Caloric Value",
            "Protein",
            "Carbohydrates",
            "Fat",
            "Nutrition Density",
        ]
    ].copy()

    results.rename(
        columns={
            "food": "Food Name",
            "Caloric Value": "Calories (kcal)",
            "Protein": "Protein (g)",
            "Carbohydrates": "Carbs (g)",
            "Fat": "Fat (g)",
        },
        inplace=True,
    )

    st.subheader(" Recommended Meals for Your Profile")
    st.write(
        f"Top 5 meals from our dataset closest to **{round(meal_cal)} kcal** per meal requirement:"
    )

    st.dataframe(results, use_container_width=True, hide_index=True)