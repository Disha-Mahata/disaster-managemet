import pandas as pd
import numpy as np
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
import folium
from streamlit_folium import folium_static
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression

st.set_page_config(layout="wide")

# ---------------------------
# 🔴 REAL-TIME DATA (USGS API)
# ---------------------------
@st.cache_data(ttl=3600)
def load_data():
    url = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month.csv"
    df = pd.read_csv(url)
    df = df[['time','latitude','longitude','mag','place']]
    df.dropna(inplace=True)
    df['time'] = pd.to_datetime(df['time'])
    df['year'] = df['time'].dt.year
    df['month'] = df['time'].dt.month
    return df

df = load_data()

# ---------------------------
# 🎯 TITLE
# ---------------------------
st.title("🌍 Smart Disaster Analysis System (Live)")

# ---------------------------
# 📊 METRICS (TOP UI)
# ---------------------------
col1, col2, col3 = st.columns(3)

col1.metric("Total Events", len(df))
col2.metric("Max Magnitude", round(df['mag'].max(),2))
col3.metric("Avg Magnitude", round(df['mag'].mean(),2))

# ---------------------------
# 🎛️ SIDEBAR FILTERS
# ---------------------------
st.sidebar.header("Filters")

min_mag = st.sidebar.slider("Minimum Magnitude", 0.0, 10.0, 4.0)
selected_month = st.sidebar.selectbox("Month", sorted(df['month'].unique()))

filtered_df = df[(df['mag'] >= min_mag) & (df['month'] == selected_month)]

# ---------------------------
# 📈 VISUALIZATION
# ---------------------------
st.subheader("Magnitude Distribution")

fig, ax = plt.subplots()
sns.histplot(filtered_df['mag'], kde=True, ax=ax)
st.pyplot(fig)

# ---------------------------
# 🔥 CLUSTERING (HIGH-RISK ZONES)
# ---------------------------
st.subheader("High Risk Clusters")

X = filtered_df[['latitude','longitude','mag']]
kmeans = KMeans(n_clusters=5, random_state=0)
filtered_df['cluster'] = kmeans.fit_predict(X)

fig2, ax2 = plt.subplots()
sns.scatterplot(x=filtered_df['longitude'], y=filtered_df['latitude'], hue=filtered_df['cluster'], ax=ax2)
st.pyplot(fig2)

# ---------------------------
# 🌍 MAP
# ---------------------------
st.subheader("Live Disaster Map")

m = folium.Map(location=[20,0], zoom_start=2)

for i in range(len(filtered_df)):
    folium.CircleMarker(
        location=[filtered_df.iloc[i]['latitude'], filtered_df.iloc[i]['longitude']],
        radius=3,
        popup=str(filtered_df.iloc[i]['mag']),
        color='red',
        fill=True
    ).add_to(m)

folium_static(m)

# ---------------------------
# 📊 TIME TREND
# ---------------------------
st.subheader("Yearly Trend")

trend = df.groupby('year').size()
st.line_chart(trend)

# ---------------------------
# 🤖 ML PREDICTION
# ---------------------------
st.subheader("Predict Magnitude")

X_ml = df[['latitude','longitude']]
y_ml = df['mag']

model = LinearRegression()
model.fit(X_ml, y_ml)

lat = st.number_input("Enter Latitude", value=20.0)
lon = st.number_input("Enter Longitude", value=77.0)

if st.button("Predict"):
    prediction = model.predict([[lat, lon]])
    st.success(f"Predicted Magnitude: {round(prediction[0],2)}")

# ---------------------------
# 🚑 INSIGHTS
# ---------------------------
st.subheader("Insights")

st.write("""
- High cluster density areas indicate risk zones  
- Certain months show increased activity  
- High magnitude zones require emergency planning  
""")

st.markdown("### 🚀 Built by Disha")