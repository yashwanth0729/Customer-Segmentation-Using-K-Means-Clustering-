import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    layout="wide"
)

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.title("Customer Segmentation Dashboard")
st.markdown("Interactive Machine Learning Dashboard using K-Means Clustering")

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

df = pd.read_csv("Mall_Customers.csv")

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

st.sidebar.header("Dashboard Controls")

k = st.sidebar.slider(
    "Select Number of Clusters",
    min_value=2,
    max_value=10,
    value=5
)

show_data = st.sidebar.checkbox("Show Raw Data")

# ---------------------------------------------------
# SHOW DATA
# ---------------------------------------------------

if show_data:
    st.subheader("Dataset Preview")
    st.dataframe(df)

# ---------------------------------------------------
# FEATURE SELECTION
# ---------------------------------------------------

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# ---------------------------------------------------
# SCALING
# ---------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------------------------------
# K-MEANS
# ---------------------------------------------------

kmeans = KMeans(
    n_clusters=k,
    random_state=42
)

df['Cluster'] = kmeans.fit_predict(X_scaled)

# ---------------------------------------------------
# KPI SECTION
# ---------------------------------------------------

total_customers = len(df)
avg_income = round(df['Annual Income (k$)'].mean(), 2)
avg_spending = round(df['Spending Score (1-100)'].mean(), 2)

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", total_customers)
col2.metric("Average Income", f"${avg_income}k")
col3.metric("Average Spending Score", avg_spending)

# ---------------------------------------------------
# SILHOUETTE SCORE
# ---------------------------------------------------

score = silhouette_score(X_scaled, df['Cluster'])

st.info(f"Silhouette Score: {score:.3f}")

# ---------------------------------------------------
# MAIN SCATTER PLOT
# ---------------------------------------------------

st.subheader("Customer Segments")

fig, ax = plt.subplots(figsize=(10, 6))

sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    palette='Set1',
    data=df,
    s=100,
    ax=ax
)

ax.set_title("Customer Segmentation using K-Means")

st.pyplot(fig)

# ---------------------------------------------------
# CLUSTER DISTRIBUTION
# ---------------------------------------------------

col4, col5 = st.columns(2)

with col4:
    st.subheader("Customers per Cluster")

    fig2, ax2 = plt.subplots()

    sns.countplot(
        x='Cluster',
        data=df,
        palette='Set2',
        ax=ax2
    )

    st.pyplot(fig2)

# ---------------------------------------------------
# GENDER DISTRIBUTION
# ---------------------------------------------------

with col5:
    st.subheader("Gender Distribution")

    fig3, ax3 = plt.subplots()

    sns.countplot(
        x='Gender',
        data=df,
        palette='coolwarm',
        ax=ax3
    )

    st.pyplot(fig3)

# ---------------------------------------------------
# AGE DISTRIBUTION
# ---------------------------------------------------

st.subheader("Age Distribution")

fig4, ax4 = plt.subplots(figsize=(10, 4))

sns.histplot(
    df['Age'],
    bins=20,
    kde=True,
    ax=ax4
)

st.pyplot(fig4)

# ---------------------------------------------------
# BUSINESS INSIGHTS
# ---------------------------------------------------

st.subheader("Business Insights")

st.markdown("""
- High-income high-spending customers are premium targets.
- Low-income low-spending customers require budget marketing strategies.
- Mid-range customers form the majority customer base.
- Clustering helps businesses personalize marketing campaigns.
""")

# ---------------------------------------------------
# DOWNLOAD BUTTON
# ---------------------------------------------------

csv = df.to_csv(index=False)

st.download_button(
    label="Download Clustered Dataset",
    data=csv,
    file_name='customer_segments.csv',
    mime='text/csv'
)