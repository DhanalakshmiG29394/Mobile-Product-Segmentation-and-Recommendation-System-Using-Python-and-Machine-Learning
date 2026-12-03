import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_icon="📱",
    page_title="Smartphone Analytics",
    layout="wide")

st.title("📱 Smartphone Review Analytics")
st.caption("Explore Smartphone reviews, customer rating, cluster and recommendations.")


with open('clustering_model.pkl', 'rb') as file:
    clustering = pickle.load(file)

# Load recommendation model
with open('recommendations_model.pkl', 'rb') as file:
    recommendation = pickle.load(file)

# Access objects
kmeans = clustering['kmeans_model']
scaler = clustering['scaler']
features = clustering['features']

rec_df = recommendation['Recommendation_df']
rec_scaler = recommendation['Scaler']
X_scaled = recommendation['X_scaled']
rec_features = recommendation['rec_features']
encoded_columns = recommendation['encoded_columns']


@st.cache_data
def load_data():
    return pd.read_csv(r"C:\Users\Dhanalakshmi\Desktop\GUVI PRACTICE\Projects\Project 4\cleaned_mobile.csv")

df = load_data()
#Data set overview

st.subheader("Dataset Overview")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Total Reviews", f"{len(df):}")
col2.metric("Brands", df["brand"].nunique())
col3.metric("Models", df['model'].nunique())
col4.metric("Average Rating", round(df["rating"].mean(), 2))
col5.metric("Mobile Price", round(df['price_usd'].iloc[0], 2))

#Navigating tabs

tab1, tab2, tab3 = st.tabs(["Dataset", "EDA", "Recommendation"])

with tab1:
    st.subheader("Smartphone Review Data")
    st.dataframe(df, use_container_width=True)

    
with tab2:

    st.subheader("Rating Distribution")

    fig, ax = plt.subplots(figsize = (8, 5))
    sns.histplot(df['rating'].dropna(),bins =10, ax=ax)
    ax.set_title("Distribution of Smartphone Ratings")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Average rating by brand")
    brand_rating = (df.groupby("brand")['rating'].mean().sort_values(ascending = False))

    st.bar_chart(brand_rating)


with tab3:

    st.subheader("📱 Smartphone Recommendation System")

    st.write("Enter your smartphone preference, I will give your similar smartphones!!")

    brand_list = sorted(df['brand'].dropna().unique())

    brand = st.selectbox("Select Brand", brand_list)

    price = st.number_input("Enter your budget in USD", min_value =1.00, value = 50.00, step= 50.0)

    rating = st.slider("Select Expected Rating", min_value = 1.0, max_value= 5.0, value = 4.0, step =0.1)

    if len(rec_df) > 0:

        top_n = st.slider(
            "Number of Recommendations",
            min_value=1,
            max_value=min(10, len(rec_df)),
            value=min(5, len(rec_df))
        )

    

    if st.button("Get Recommendations"):


        user_encoded = pd.DataFrame(0, index=[0], columns = encoded_columns)

        user_encoded['price_usd'] = np.log1p(price)
        user_encoded['rating'] = rating
    

        brand_column = f"brand_{brand}"

        if brand_column in user_encoded.columns:
            user_encoded.loc[0,brand_column] =1

        user_scaled = rec_scaler.transform(user_encoded)

        similarity_scores = cosine_similarity(user_scaled, X_scaled)[0]

        top_indices = np.argsort(similarity_scores)[::-1][:top_n]

        result = rec_df.iloc[top_indices][['brand', 'model', 'price_usd', 'rating']].copy()

        result['similarity_score'] =  np.round(similarity_scores[top_indices], 4)

        st.subheader("Recommended Smartphones")

        st.dataframe(result.reset_index(drop= True), use_container_width = True)

        st.success("Recommendations generated successfully!")

    else:
        st.warning("No recommendations available.")
    











































































































