import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import streamlit as st

from app_demo.demo_helpers import (
    MODEL_INFO, analyze_text, decision, feature_names,
    load_models, load_stress_cases, run_stress_tests,
)

APP_FOLDER = os.path.dirname(os.path.abspath(__file__))
STRESS_FILE = os.path.join(APP_FOLDER, "stress_tests.csv")

MAX_CHARS = 100

@st.cache_resource
def get_models():
    return load_models()

@st.cache_resource
def get_feature_names():
    models = get_models()
    return {
        name: feature_names(models[name])
        for name in MODEL_INFO
    }

st.set_page_config(page_title="Toxicity Bias Demo")
st.title("Toxicity Bias Demo")

models = get_models()
names = get_feature_names()

tab1, tab2 = st.tabs(["Try a comment", "Stress tests"])

with tab1:

    with st.form("check_form"):
        text = st.text_area(
            "Comment",
            max_chars=MAX_CHARS,
            height=80
        )
        checked = st.form_submit_button("Check")

    if checked:
        if not text.strip():
            st.warning("Please type a comment.")
        else:
            rows = []
            word_tables = {}

            for name in MODEL_INFO:
                info = MODEL_INFO[name]

                score, words = analyze_text(
                    models[name], text, names[name]
                )

                word_tables[name] = words

                rows.append({
                    "Model": info["label"],
                    "Score": round(score, 3),
                    "Cut-off": info["threshold"],
                    "Decision": decision(score, info["threshold"]),
                })

            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True
            )

            with st.expander("Word contributions"):
                for name in MODEL_INFO:
                    st.write(MODEL_INFO[name]["label"])

                    if word_tables[name].empty:
                        st.write("No known words.")
                    else:
                        st.dataframe(
                            word_tables[name],
                            hide_index=True
                        )


with tab2:

    cases = load_stress_cases(STRESS_FILE)

    st.write(f"{len(cases)} test cases")

    if st.button("Run all tests"):
        results = run_stress_tests(models, cases)

        for name in MODEL_INFO:
            column = name + "_pass"
            results[column] = [
                "Pass" if passed else "FAIL"
                for passed in results[column]
            ]

        score_rows = []

        for name in MODEL_INFO:
            passed = (results[name + "_pass"] == "Pass").sum()

            score_rows.append({
                "Model": MODEL_INFO[name]["label"],
                "Passed": f"{passed} / {len(results)}",
            })

        st.subheader("Summary")
        st.dataframe(
            pd.DataFrame(score_rows),
            hide_index=True
        )

        results = results.rename(columns={
            "category": "Type",
            "text": "Comment",
            "expected": "Expected",
            "lr_score": "Baseline score",
            "lr_pass": "Baseline",
            "lr_balance_0.5_score": "Final score",
            "lr_balance_0.5_pass": "Final",
        })

        st.subheader("Results")
        st.dataframe(
            results,
            hide_index=True
        )
