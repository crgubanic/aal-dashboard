# ----------------------------------------------------------
# Streamlit App: Australian Apparel Sales Dashboard
# Author: Chris G.
# Purpose: Showcase Data Analytics + ML Skills
# Deployable on GitHub + Streamlit Cloud
# ----------------------------------------------------------

import streamlit as st
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
import altair as alt

# --- Page Setup ---
st.set_page_config(page_title="Australian Apparel Sales Dashboard", layout="wide")
st.title("👕 Australian Apparel Sales Dashboard")
st.markdown("""
An interactive dashboard demonstrating **data analytics**, **normalization**, and a simple **machine learning model** 
based on *Australian Apparel Sales Q4 2020* data.
""")

# --- Load Data ---
@st.cache_data
def load_data():
    df = pd.read_csv("AusApparalSales4thQrt2020.csv")
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df['Quarter'] = df['Date'].dt.quarter
    return df

df = load_data()

# --- Sidebar Filters ---
st.sidebar.header("🔍 Filters")
state = st.sidebar.selectbox("Select a State", sorted(df['State'].unique()))
quarter = st.sidebar.selectbox("Select a Quarter", sorted(df['Quarter'].unique()))

filtered_df = df[(df['State'] == state) & (df['Quarter'] == quarter)]

# --- KPIs ---
st.markdown("## 📈 Key Performance Indicators")
col1, col2, col3 = st.columns(3)
col1.metric("Total Sales", f"${filtered_df['Sales'].sum():,.0f}")
col2.metric("Average Units", f"{filtered_df['Unit'].mean():.2f}")
col3.metric("Records", f"{len(filtered_df)}")

# --- Normalization ---
scaler = MinMaxScaler()
df[['Sales', 'Unit']] = scaler.fit_transform(df[['Sales', 'Unit']])

# --- Tabs Layout ---
tab1, tab2, tab3 = st.tabs(["📊 Sales by Group", "📈 Sales Over Time", "🤖 Predictive Insights"])

# --- Tab 1: Group Comparison ---
with tab1:
    st.markdown(f"### Total Sales by Group in {state} (Q{quarter})")
    group_chart = alt.Chart(filtered_df).mark_bar().encode(
        x=alt.X('Group', sort='-y'),
        y='sum(Sales):Q',
        color='Group'
    ).properties(height=400)
    st.altair_chart(group_chart, use_container_width=True)

# --- Tab 2: Sales Over Time ---
with tab2:
    st.markdown(f"### Daily Sales Trend in {state} (Q{quarter})")
    time_chart = alt.Chart(filtered_df).mark_line(point=True).encode(
        x='Date:T',
        y='Sales:Q',
        color='Group'
    ).properties(height=400)
    st.altair_chart(time_chart, use_container_width=True)

# --- Tab 3: Simple ML Prediction ---
with tab3:
    st.markdown("### Predicting Sales from Unit Values (Simple Regression Model)")

    # Build Model
    model = LinearRegression()
    model.fit(filtered_df[['Unit']], filtered_df[['Sales']])

    # Simulate user input for unit value
    unit_value = st.slider("Select Unit Value (Normalized 0–1)", 0.0, 1.0, 0.5, 0.01)
    predicted_sales = model.predict([[unit_value]])[0][0]

    st.write(f"📈 **Predicted normalized Sales** for Unit={unit_value:.2f}: **{predicted_sales:.2f}**")
    st.caption("This uses a simple linear regression model for demonstration purposes.")

# --- Footer ---
st.markdown("---")
st.caption("Created by **Chris G.** • Data Analytics | Machine Learning | Streamlit Dashboard")