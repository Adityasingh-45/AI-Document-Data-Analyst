
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tempfile
import os

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage, AIMessage

from rag.rag_chain import build_retriever, answer_question

from data_analysis.data_loader import load_dataset
from data_analysis.data_summary import (
    convert_date_columns,
    extract_date_features
)
from data_analysis.report_generator import generate_report


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="AI Document & Data Analyst",
    page_icon="🤖",
    layout="wide"
)


# --------------------------------
# SESSION STATE
# --------------------------------

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "rag_history" not in st.session_state:
    st.session_state.rag_history = []

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

if "df" not in st.session_state:
    st.session_state.df = None

if "report" not in st.session_state:
    st.session_state.report = None

if "processed_file" not in st.session_state:
    st.session_state.processed_file = None


# --------------------------------
# HEADER
# --------------------------------

st.title("🤖 AI Document & Data Analyst Assistant")

st.write(
    "Upload your document or dataset and let AI help you."
)

st.divider()


# --------------------------------
# FILE UPLOAD
# --------------------------------

st.sidebar.header("Upload Your File")

uploaded_file = st.sidebar.file_uploader(
    "Choose a file",
    type=["pdf", "docx", "txt", "csv", "xlsx"]
)


if uploaded_file is not None:

    st.sidebar.success(
        f"Selected: {uploaded_file.name}"
    )

    if st.sidebar.button("Process File"):

        try:
            suffix = os.path.splitext(uploaded_file.name)[1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                file_path = temp_file.name

            st.session_state.processed_file = uploaded_file.name

            # Clear previous results
            st.session_state.retriever = None
            st.session_state.rag_history = []
            st.session_state.chat_messages = []
            st.session_state.df = None
            st.session_state.report = None

            # ----------------------------
            # DOCUMENT RAG
            # ----------------------------

            if suffix.lower() in [".pdf", ".docx", ".txt"]:

                with st.spinner("Processing document..."):

                    retriever = build_retriever(file_path)

                    st.session_state.retriever = retriever

                st.sidebar.success("Document processed successfully!")

            # ----------------------------
            # DATA ANALYSIS
            # ----------------------------

            elif suffix.lower() in [".csv", ".xlsx"]:

                with st.spinner("Analyzing dataset..."):

                    df = load_dataset(file_path)

                    if df is None:
                        raise ValueError("Dataset could not be loaded.")

                    df = convert_date_columns(df)
                    df = extract_date_features(df)

                    st.session_state.df = df

                    report = generate_report(df)

                    st.session_state.report = report

                st.sidebar.success("Dataset analyzed successfully!")

        except Exception as e:

            st.error(f"Processing Error: {e}")


# --------------------------------
# DOCUMENT CHATBOT
# --------------------------------

if st.session_state.retriever is not None:

    st.subheader("📚 Document Chatbot")

    st.caption(
        f"Current document: {st.session_state.processed_file}"
    )

    # Display previous messages
    for message in st.session_state.chat_messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    user_question = st.chat_input(
        "Ask a question about your document..."
    )

    if user_question:

        st.session_state.chat_messages.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):

            with st.spinner("Finding the answer..."):

                try:
                    response = answer_question(
                        st.session_state.retriever,
                        user_question,
                        st.session_state.rag_history
                    )

                    st.markdown(response)

                    st.session_state.rag_history.append(
                        HumanMessage(content=user_question)
                    )

                    st.session_state.rag_history.append(
                        AIMessage(content=response)
                    )

                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": response
                    })

                except Exception as e:

                    st.error(f"Chatbot Error: {e}")


# --------------------------------
# DATA ANALYSIS DASHBOARD
# --------------------------------

if st.session_state.df is not None:

    df = st.session_state.df

    st.subheader("📊 Data Analysis Dashboard")

    st.caption(
        f"Current dataset: {st.session_state.processed_file}"
    )

    # Dataset metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))
    col4.metric("Duplicate Rows", int(df.duplicated().sum()))

    # Dataset preview
    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(100),
        use_container_width=True
    )

    # Dataset information
    tab1, tab2, tab3, tab4 = st.tabs([
        "Statistics",
        "Missing Values",
        "Visualizations",
        "Report"
    ])

    with tab1:

        st.subheader("Statistical Summary")

        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

    with tab2:

        st.subheader("Missing Values")

        missing = df.isnull().sum()
        missing = missing[missing > 0].sort_values(
            ascending=False
        )

        if missing.empty:
            st.success("No missing values found.")

        else:
            missing_df = missing.reset_index()
            missing_df.columns = ["Column", "Missing Count"]

            st.dataframe(
                missing_df,
                use_container_width=True
            )

            fig, ax = plt.subplots(figsize=(10, 5))

            missing.plot(kind="bar", ax=ax)

            ax.set_title("Missing Values by Column")
            ax.set_xlabel("Columns")
            ax.set_ylabel("Missing Count")

            plt.xticks(rotation=45, ha="right")
            plt.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

    with tab3:

        st.subheader("Data Visualizations")

        numerical_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        categorical_columns = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        if numerical_columns:

            selected_num = st.selectbox(
                "Select numerical column",
                numerical_columns
            )

            fig, ax = plt.subplots(figsize=(8, 4))

            sns.histplot(
                data=df,
                x=selected_num,
                kde=True,
                ax=ax
            )

            ax.set_title(f"Distribution of {selected_num}")

            st.pyplot(fig)
            plt.close(fig)

        if categorical_columns:

            suitable_columns = [
                col for col in categorical_columns
                if df[col].nunique() <= 20
            ]

            if suitable_columns:

                selected_cat = st.selectbox(
                    "Select categorical column",
                    suitable_columns
                )

                counts = df[selected_cat].value_counts(
                    dropna=False
                ).head(20)

                fig, ax = plt.subplots(figsize=(8, 4))

                counts.plot(kind="bar", ax=ax)

                ax.set_title(f"Distribution of {selected_cat}")
                ax.set_xlabel(selected_cat)
                ax.set_ylabel("Count")

                plt.xticks(rotation=45, ha="right")
                plt.tight_layout()

                st.pyplot(fig)
                plt.close(fig)

        if len(numerical_columns) >= 2:

            st.subheader("Correlation Heatmap")

            fig, ax = plt.subplots(figsize=(10, 6))

            correlation = df[numerical_columns].corr()

            sns.heatmap(
                correlation,
                annot=True,
                cmap="coolwarm",
                ax=ax
            )

            st.pyplot(fig)
            plt.close(fig)

    with tab4:

        st.subheader("Download Analysis Report")

        if st.session_state.report:

            st.download_button(
                label="Download TXT Report",
                data=st.session_state.report,
                file_name="analysis_report.txt",
                mime="text/plain"
            )

            st.success("Your report is ready!")

st.divider()

st.caption("AI Document & Data Analyst Assistant | Built with Python and Streamlit")
