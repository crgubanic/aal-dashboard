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
    df_original = pd.read_csv("AusApparalSales4thQrt2020.csv")
    df_original['Date'] = pd.to_datetime(df_original['Date'], format='%d-%b-%y', errors='coerce')
    df_original['Sales'] = pd.to_numeric(df_original['Sales'], errors='coerce')
    df_original['Unit'] = pd.to_numeric(df_original['Unit'], errors='coerce')
    return df_original

df_original = load_data()

df_original['Group'] = df_original['Group'].str.strip().str.title()

# --- Create a working copy for normalization and ML ---

df = df_original.copy()

# Clean 'State' column
df_original['State'] = df_original['State'].str.strip()

# --- Sidebar Filters ---
st.sidebar.header("🔍 Filters")
state = st.sidebar.selectbox("Select a State", sorted(df_original['State'].unique()))

# Filtered dataframe for KPIs and charts
df_state = df_original[df_original['State'] == state].sort_values('Date')

# --- KPIs ---
st.markdown("## 📈 Key Performance Indicators")
col1, col2, col3 = st.columns(3)
col1.metric("Total Sales", f"AUD ${df_state['Sales'].sum():,.0f}")
col2.metric("Average Units per Sale", f"{df_state['Unit'].mean():.2f}")
col3.metric(f"Total sales records for {state}", f"{df_state['Sales'].count()}")

# --- Normalization (only for ML) ---
scaler = MinMaxScaler()
df[['Sales', 'Unit']] = scaler.fit_transform(df[['Sales', 'Unit']])

# --- Tabs Layout ---
st.markdown("💡 Click a tab below to explore: **Sales by Group, Sales Over Time, Predictive Insights**")
tab1, tab2, tab3 = st.tabs(["📊 Sales by Group", "📈 Sales Over Time", "🤖 Predictive Insights"])

# --- Tab 1: Group Comparison ---
with tab1:
    st.markdown(f"### Total Sales by Group in {state}")
    
    df_tab1 = df_state.dropna(subset=['Group', 'Sales']).copy()
    df_tab1['Sales'] = pd.to_numeric(df_tab1['Sales'], errors='coerce')
    
    #Define groups and color scale
    group_color_map = {
        'Kids': '#6B5B95',
        'Men': '#3498DB',
        'Seniors': '#2ECC71',
        'Women': '#FF6F61'
    }
    
    groups_in_state = df_tab1['Group'].unique().tolist()
    color_scale = alt.Scale(
        domain=list(group_color_map.keys()),
        range=list(group_color_map.values())
    )
    
    group_chart = alt.Chart(df_tab1).mark_bar().encode(
        x=alt.X('Group:N',
                sort=alt.EncodingSortField(field='Sales', op='sum', order='descending'),
                axis=alt.Axis(labelAngle=0)),
        y=alt.Y('sum(Sales):Q', title='Total Sales (AUD)'),
        color=alt.Color('Group:N', scale=color_scale)
    ).properties(height=400)
    
    st.altair_chart(group_chart, use_container_width=True)

# --- Tab 2: Sales Over Time ---
with tab2:
    st.markdown(f"### Daily Sales Trend in {state}")
    
    #Step 1: Filter out missing or invalid rows
    df_tab2 = df_state.dropna(subset=['Date', 'Sales', 'Group']).copy()
    
    #Step 2: Ensure proper types (robust parsing)
    df_tab2['Date'] = (
        df_tab2['Date']
        .astype(str)
        .str.strip()
        .str.replace(r'\s+', ' ', regex=True)
    )

    # Try parsing with flexible format (handles "08-Oct-20" etc.)
    df_tab2['Date'] = pd.to_datetime(df_tab2['Date'], errors='coerce', infer_datetime_format=True)
    df_tab2['Sales'] = pd.to_numeric(df_tab2['Sales'], errors='coerce')
    df_tab2 = df_tab2.dropna(subset=['Date', 'Sales'])
    
    #Step 3: combine same-day sales
    df_daily = df_tab2.groupby(['Date', 'Group'], as_index=False)['Sales'].sum()
    
    #Step 4: Sort chronologically
    df_tab2 = df_tab2.sort_values('Date')
    
    #Step 5: Built Altair chart
    time_chart = alt.Chart(df_daily).mark_line(point=True).encode(
        x=alt.X('Date:T', title='Date', axis=alt.Axis(labelAngle=0, format='%d-%b')),
        y=alt.Y('Sales:Q', title='Sales (AUD)'),
        color=alt.Color('Group:N', scale=color_scale)
    ).properties(height=400)
    
    st.altair_chart(time_chart, use_container_width=True)

# --- Tab 3: Predictive Insights (Quarterly Scale) ---
with tab3:
    st.markdown("### 🤖 Predicted Quarterly Sales Based on Units Sold")
    
    st.markdown("""
Use the slider below to explore **how selling a percentage of total units in the state** affects the **total predicted sales** for the quarter.

- **0%** corresponds to selling none of the state’s units  
- **100%** corresponds to selling all units in the quarter
""")

    # Use per-state filtered dataframe
    df_state_model = df_state.copy()

    # Compute total units and average sale per unit for the quarter
    total_units_quarter = df_state_model['Unit'].sum()
    total_sales_quarter = df_state_model['Sales'].sum()
    avg_sale_per_unit = total_sales_quarter / total_units_quarter

    # Slider: 0–100% of units sold
    slider_value = st.slider(
        "Select % of units sold relative to total units this quarter",
        0.0, 1.0, 0.5, 0.01,
        key="predictive_units_quarter_slider"
    )

    # Compute predicted total sales
    units_selected_total = slider_value * total_units_quarter
    predicted_total_sales = units_selected_total * avg_sale_per_unit

    st.markdown(f"**Predicted total sales for {slider_value*100:.0f}% of units sold:** AUD ${predicted_total_sales:,.2f}")
    st.caption("This prediction is scaled to the full quarter and is based on historical average sale per unit.")

# --- Footer ---
st.markdown("---")
st.caption("Created by **Chris G.** • Data Analytics | Machine Learning | Streamlit Dashboard")
st.caption("Dark screens can save energy and eye strain!")