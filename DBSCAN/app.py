import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

# PAGE CONFIG

st.set_page_config(
    page_title="Credit Card Fraud Detection using DBSCAN",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection using DBSCAN")

# LOAD DATA

@st.cache_data
def load_data():
    df = pd.read_csv("creditcard_sample.csv")

    # Sample data for faster DBSCAN
    df = df.sample(10000, random_state=42)

    return df

df = load_data()

# DATASET INFO

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Transactions", len(df))

with col2:
    st.metric("Fraud Cases", int(df["Class"].sum()))

with col3:
    st.metric("Features", df.shape[1] - 1)

# DATA PREVIEW

st.subheader("Dataset Preview")
st.dataframe(df.head())

# CLASS DISTRIBUTION

st.subheader("Fraud vs Non-Fraud Distribution")

fig, ax = plt.subplots(figsize=(6,4))

sns.countplot(
    x="Class",
    data=df,
    ax=ax
)

ax.set_title("Fraud vs Non-Fraud Transactions")

st.pyplot(fig)


# AMOUNT DISTRIBUTION

st.subheader("Transaction Amount Distribution")

fig, ax = plt.subplots(figsize=(8,4))

sns.histplot(
    df["Amount"],
    bins=50,
    kde=True,
    ax=ax
)

ax.set_title("Transaction Amount")

st.pyplot(fig)

# SIDEBAR

st.sidebar.header("DBSCAN Parameters")

eps = st.sidebar.slider(
    "EPS",
    min_value=0.1,
    max_value=5.0,
    value=2.0,
    step=0.1
)

min_samples = st.sidebar.slider(
    "Min Samples",
    min_value=2,
    max_value=20,
    value=5
)

# RUN BUTTON

if st.button("🚀 Run Fraud Detection"):

    st.info("Running DBSCAN... Please wait.")

    # Features
    X = df.drop("Class", axis=1)

    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # DBSCAN
    model = DBSCAN(
        eps=eps,
        min_samples=min_samples
    )

    clusters = model.fit_predict(X_scaled)

    df["Cluster"] = clusters

    # Metrics
    n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
    n_noise = list(clusters).count(-1)

    st.success("DBSCAN Completed Successfully!")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Clusters Found", n_clusters)

    with col2:
        st.metric("Outliers Detected", n_noise)

    # PCA VISUALIZATION

    st.subheader("PCA Cluster Visualization")

    pca = PCA(n_components=2)

    pca_result = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(10,6))

    scatter = ax.scatter(
        pca_result[:,0],
        pca_result[:,1],
        c=clusters,
        cmap="rainbow",
        s=15
    )

    ax.set_title("DBSCAN Clusters")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")

    plt.colorbar(scatter)

    st.pyplot(fig)

    # CLUSTER DISTRIBUTION


    st.subheader("Cluster Distribution")

    cluster_counts = pd.Series(clusters).value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8,5))

    cluster_counts.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Cluster Counts")

    st.pyplot(fig)
    
    # FRAUD TABLE

    st.subheader("Potential Fraud Transactions")

    fraud_df = df[df["Cluster"] == -1]

    st.write(f"Detected {len(fraud_df)} suspicious transactions")

    st.dataframe(
        fraud_df.sort_values(
            by="Amount",
            ascending=False
        ).head(20)
    )

    # CLUSTERED DATASET
   

    st.subheader("Clustered Dataset")

    st.dataframe(df.head())
