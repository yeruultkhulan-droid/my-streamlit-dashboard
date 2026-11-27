
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(layout="wide")


data = pd.read_csv("data.csv")

apriori_items = pd.read_csv("apriori_itemsets.csv")
eclat_items = pd.read_csv("eclat_itemsets.csv")
apriori_rules = pd.read_csv("apriori_rules.csv")
eclat_rules = pd.read_csv("eclat_rules.csv")


st.title("Retail Market Basket Analysis")
st.write("Interactive Dashboard using Apriori and ECLAT")



sales_trend = (
    data.groupby("WEEK_NO")["SALES_VALUE"].sum()
    .reset_index()
)

fig1 = px.line(
    sales_trend,
    x="WEEK_NO",
    y="SALES_VALUE",
    markers=True,
    title="Weekly Sales Performance",
    labels={
        "WEEK_NO": "Week Number",
        "SALES_VALUE": "Total Sales ($)"
    }
)

fig1.update_layout(
    template="plotly_white",
    title_x=0.5,
    width=1000,
    height=550,
    xaxis=dict(
        tickmode="linear",
        dtick=10,
        tickprefix="Week "
    )
)

fig1.update_traces(
    marker_color="#4C78A8"
)

top_categories = (
    data[data["COMMODITY_DESC"] != "COUPON MISC ITEMS"]
    .groupby("COMMODITY_DESC")["QUANTITY"]
    .sum()
    .nlargest(10)
    .reset_index()
    .sort_values("QUANTITY", ascending=True)
)

fig2 = px.bar(
    top_categories,
    x="QUANTITY",
    y="COMMODITY_DESC",
    orientation="h",
    text="QUANTITY",
    title="Top 10 Most Purchased Product Categories",
    labels={
        "QUANTITY": "Total Quantity Purchased",
        "COMMODITY_DESC": "Product Category"
    }
)

fig2.update_traces(
    textposition="outside",
    marker_color="#4C78A8"
)

fig2.update_layout(
    template="plotly_white",
    title_x=0.5,
    width=1000,
    height=550,
    xaxis_title="Total Quantity Purchased",
    yaxis_title="Product Category",
    showlegend=False
)


weekly_summary = (
    data.groupby("WEEK_NO")
    .agg(
        Total_Sales=("SALES_VALUE", "sum"),
        Unique_Products=("PRODUCT_ID", "nunique")
    )
    .reset_index()
)

fig3 = px.line(
    weekly_summary,
    x="WEEK_NO",
    y="Unique_Products",
    markers=True,
    title="Number of Different Products Sold Each Week",
    labels={
        "WEEK_NO": "Week Number",
        "Unique_Products": "Number of Unique Products"
    }
)

fig3.update_layout(
    template="plotly_white",
    title_x=0.5,
    height=550,
    width=1000,
    xaxis_title="Total Quantity Purchased",
    yaxis_title="Product Category",
    showlegend=False
)



fig4 = make_subplots(
    specs=[[{"secondary_y": True}]]
)

fig4.add_trace(
    go.Scatter(
        x=weekly_summary["WEEK_NO"],
        y=weekly_summary["Total_Sales"],
        name="Total Sales ($)",
        mode="lines+markers",
        line=dict(color="#4C78A8")
    ),
    secondary_y=False
)

fig4.add_trace(
    go.Scatter(
        x=weekly_summary["WEEK_NO"],
        y=weekly_summary["Unique_Products"],
        name="Unique Products",
        mode="lines+markers",
        line=dict(color="#F58518")
    ),
    secondary_y=True
)

fig4.update_layout(
    template="plotly_white",
    title="Weekly Sales and Product Variety",
    title_x=0.5,
    width=1000,
    height=550,
    hovermode="x unified",
    legend=dict(
        orientation="h",
        y=1.1
    )
)

fig4.update_xaxes(
    title_text="Week Number",
    tickmode="linear",
    dtick=10,
    tickprefix="Week "
)

fig4.update_yaxes(
    title_text="Total Sales ($)",
    secondary_y=False
)

fig4.update_yaxes(
    title_text="Number of Unique Products",
    secondary_y=True
)



total_sales = data["SALES_VALUE"].sum()
total_transactions = data["BASKET_ID"].nunique()
total_customers = data["household_key"].nunique()

basket_size = data.groupby("BASKET_ID")["QUANTITY"].sum()
average_basket_size = basket_size.mean()

st.subheader("Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Sales", f"${total_sales:,.2f}")
col2.metric("Total Transactions", f"{total_transactions:,}")
col3.metric("Unique Customers", f"{total_customers:,}")
col4.metric("Average Basket Size", f"{average_basket_size:.2f}")

import ast
def format_rule_items(value):

    if isinstance(value, (set, frozenset, list, tuple)):
        items = list(value)

    else:
        text = str(value).strip()

        try:
            if text.startswith("frozenset("):
                text = text[len("frozenset("):-1]

            parsed = ast.literal_eval(text)

            if isinstance(parsed, (set, frozenset, list, tuple)):
                items = list(parsed)
            else:
                items = [parsed]

        except (ValueError, SyntaxError):
            text = text.strip("{}[]()")
            items = [
                x.strip().strip("'\"")
                for x in text.split(",")
                if x.strip()
            ]

    return " + ".join(sorted(str(item) for item in items))

top_rules_apriori = (
    apriori_rules[
        (apriori_rules["lift"] >= 2) &
        (apriori_rules["confidence"] >= 0.5)
    ]
    .sort_values(by="lift", ascending=False)
    .head(3))
top_rules_eclat = (
    eclat_rules[
        (eclat_rules["lift"] >= 2) &
        (eclat_rules["confidence"] >= 0.5)
    ]
    .sort_values(by="lift", ascending=False)
    .head(3)
)


apriori_data = top_rules_apriori.copy()
apriori_data["Algorithm"] = "Apriori"

eclat_data = top_rules_eclat.copy()
eclat_data["Algorithm"] = "ECLAT"

plot_data = pd.concat(
    [apriori_data, eclat_data],
    ignore_index=True
)

def format_items(x):
    if isinstance(x, str):
        try:
            x = eval(x)
        except:
            return x

    return " + ".join(sorted(map(str, x)))

plot_data["Rule"] = (
    plot_data["antecedents"].apply(format_items)
    + " → "
    + plot_data["consequents"].apply(format_items))

plot_data["Support (%)"] = plot_data["support"] * 100

fig5 = px.bar(
    plot_data.sort_values("lift"),
    x="lift",
    y="Rule",
    color="Algorithm",
    barmode="group",
    orientation="h",
    color_discrete_map={
        "Apriori": "#1f77b4",
        "ECLAT": "#ff7f0e"},
    hover_data={
        "confidence": ":.3f",
        "Support (%)": ":.2f",
        "Algorithm": True},
    title="Comparison of Product Association Rules: Apriori vs ECLAT",
    labels={
        "lift": "Lift",
        "Rule": "Product Association Rule",
        "Algorithm": "Algorithm"})

fig5.update_layout(
    template="plotly_white",
    title_x=0.5,
    width=1000,
    height=550
)

st.plotly_chart(fig5, use_container_width=True)

st.subheader("Weekly Sales Performance")
st.plotly_chart(fig1, use_container_width=True)

st.divider()

st.subheader("Top 10 Most Purchased Product Categories")
st.plotly_chart(fig2, use_container_width=True)

st.divider()

st.subheader("Number of Different Products Sold Each Week")
st.plotly_chart(fig3, use_container_width=True)

st.divider()

st.subheader("Weekly Sales and Product Variety")
st.plotly_chart(fig4, use_container_width=True)

st.divider()

st.subheader("Apriori and ECLAT Association Rules")
st.plotly_chart(
    fig5,
    use_container_width=True,
    key="apriori_eclat_comparison"
)

st.divider()

st.subheader("Apriori Frequent Itemsets")
st.dataframe(apriori_items, use_container_width=True)

st.subheader("ECLAT Frequent Itemsets")
st.dataframe(eclat_items, use_container_width=True)
