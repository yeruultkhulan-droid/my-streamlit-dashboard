
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Retail Market Basket Analysis",
    page_icon="o",
    layout="wide"
)

st.title(" Retail Market Basket Analysis")
st.write("Interactive Dashboard using Apriori and ECLAT")

apriori_items = pd.read_csv("apriori_itemsets.csv")
eclat_items = pd.read_csv("eclat_itemsets.csv")
apriori_rules = pd.read_csv("apriori_rules.csv")
eclat_rules = pd.read_csv("eclat_rules.csv")
