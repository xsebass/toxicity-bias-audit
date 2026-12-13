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
    names = {}
    for name in MODEL_INFO:
        names[name] = feature_names(models[name])
    return names


st.set_page_config(page_title="Toxicity Bias Demo")
st.title("Toxicity Bias Demo")
st.write(
    "Toxicity classifiers often flag harmless comments just because they mention "
    "an identity, like \"gay\" or \"Muslim\". This demo compares our **baseline model** "
    "with our **final model**, which was retrained to reduce that bias."
)
st.caption(
    "Models: TF-IDF + Logistic Regression, trained on the Jigsaw Unintended Bias dataset. "
    "Nothing you type is saved."
)

models = get_models()
names = get_feature_names()

tab1, tab2 = st.tabs(["Try a comment", "Stress tests"])


with tab1:
    st.write("Type a comment and press **Check** (or Ctrl+Enter).")

    # A form only runs the models when Check is pressed, not on every key press.
    with st.form("check_form"):
        text = st.text_area("Comment", placeholder="e.g. I am a gay man",
                            max_chars=MAX_CHARS, height=80)
        checked = st.form_submit_button("Check", type="primary")

    if checked:
        if text.strip() == "":
            st.warning("Please type a comment first.")
        else:
            rows = []
            word_tables = {}
            for name in MODEL_INFO:
                info = MODEL_INFO[name]
                # One pass gives both the score and the words behind it.
                score, words = analyze_text(models[name], text, names[name])
                word_tables[name] = words
                rows.append({
                    "Model": info["label"],
                    "Score": round(score, 3),
                    "Cut-off": info["threshold"],
                    "Decision": decision(score, info["threshold"]),
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True)

            st.caption(
                "**Score**: how toxic the model thinks the comment is, from 0 (harmless) "
                "to 1 (toxic). **Cut-off**: if the score is at or above it, the comment "
                "is blocked. Each cut-off was chosen on validation data to get the best F1. "
                "**Baseline** is trained on the data as it is. The **final model** is "
                "trained with extra copies of harmless comments that mention identities, "
                "so it learns that identity words alone are not toxic."
            )

            with st.expander("Which words raised the score?"):
                st.caption(
                    "Each number is how much a word pushes the score up (positive) or "
                    "down (negative) inside the model. Compare the identity words "
                    "between the two models."
                )
                for name in MODEL_INFO:
                    st.write("**" + MODEL_INFO[name]["label"] + "**")
                    if len(word_tables[name]) == 0:
                        st.write("No known words in this comment.")
                    else:
                        st.dataframe(word_tables[name], hide_index=True)


with tab2:
    st.write(
        "Hand-written tricky comments, each with the answer a person would give. "
        "They check where the models work and where they break: insults hidden with "
        "symbols, negation, sarcasm, other languages, and empty input."
    )

    cases = load_stress_cases(STRESS_FILE)

    with st.expander("See the " + str(len(cases)) + " test comments"):
        st.dataframe(cases, hide_index=True)

    if st.button("Run all tests", type="primary"):
        results = run_stress_tests(models, cases)

        for name in MODEL_INFO:
            column = name + "_pass"
            words = []
            for passed in results[column]:
                if passed:
                    words.append("pass")
                else:
                    words.append("FAIL")
            results[column] = words

        score_rows = []
        for name in MODEL_INFO:
            passed = (results[name + "_pass"] == "pass").sum()
            score_rows.append({
                "Model": MODEL_INFO[name]["label"],
                "Passed": str(passed) + " of " + str(len(results)),
            })
        st.dataframe(pd.DataFrame(score_rows), hide_index=True)

        results = results.rename(columns={
            "category": "Type",
            "text": "Comment",
            "expected": "Expected",
            "lr_score": "Baseline score",
            "lr_pass": "Baseline",
            "lr_balance_0.5_score": "Final score",
            "lr_balance_0.5_pass": "Final",
        })
        st.dataframe(results, hide_index=True)

        st.caption(
            "A test passes when the model's decision (score at or above the cut-off = toxic) "
            "matches the expected answer. Both models fail on the same kinds of comments: "
            "**counter-speech** and **negation** (\"you are not stupid\") are blocked because "
            "the models count words and do not understand meaning, and **sarcasm** is missed "
            "because it has no rude words. The final model gives lower scores to the identity "
            "statements, but some are still above the cut-off."
        )