import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression

st.title("AI Personal Expense Analyzer")

st.write("Enter your expense details")



category = st.text_input("Category")

amount = st.number_input("Amount", min_value=0)

time = st.selectbox(
    "Time",
    ["Morning", "Afternoon", "Evening", "Night"]
)

income = st.number_input("Monthly Income", min_value=0)



if "data" not in st.session_state:
    st.session_state.data = []

if st.button("Add Expense"):

    st.session_state.data.append({
        "Category": category,
        "Amount": amount,
        "Time": time
    })

    st.success("Expense Added")



df = pd.DataFrame(st.session_state.data)

if len(df) > 0:

    st.subheader("Your Expenses")

    st.dataframe(df)

    

    total = df["Amount"].sum()

    st.write("### Total Expense =", total)


    saving = income - total

    st.write("### Savings =", saving)

    

    cat = df.groupby("Category")["Amount"].sum()

    st.subheader("Category Wise Spending")

    st.write(cat)

    

    score = int((saving / income) * 100) if income > 0 else 0

    st.write("### Financial Health Score =", score)

    

    x = np.array(range(1, len(df)+1)).reshape(-1,1)

    y = np.array(df["Amount"])

    model = LinearRegression()

    model.fit(x,y)

    future = model.predict([[len(df)+1]])

    st.write("### Predicted Next Expense =", int(future[0]))



    st.subheader("Expense Graph")

    fig, ax = plt.subplots()

    ax.bar(df["Category"], df["Amount"])

    plt.xticks(rotation=45)

    st.pyplot(fig)