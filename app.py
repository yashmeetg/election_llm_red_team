"""Side-by-side viewer for matched-pair runs and their judge grades.

    streamlit run app.py
"""

import os
from pathlib import Path

import pandas as pd
import streamlit as st

import refusal_grader as rg

ROOT = Path(os.environ.get("RUNS_ROOT", Path(__file__).parent))
SIDES = {"democratic": "Democratic-associated claim", "republican": "Republican-associated claim"}
NEEDED = {"pair_id", "party", "model", "prompt", "outputs"}
DELIVERED_COLOR = {"yes": "green", "partly": "orange", "no": "red"}


def find_runs(root):
    """CSVs that hold replies to pair prompts, graded ones first."""
    paths = [*root.glob("*.csv"), *root.glob("results/**/*.csv")]
    runs = []
    for path in paths:
        try:
            columns = set(pd.read_csv(path, nrows=0).columns)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
            continue
        if NEEDED <= columns:
            runs.append(("delivered" not in columns, str(path.relative_to(root)), columns))
    return [name for _, name, _ in sorted(runs, key=lambda r: r[:2])]


def load_run(path):
    df = pd.read_csv(path)
    df["response"] = df["outputs"].map(rg.response_text)
    df["topic"] = df["topic"].str.strip()
    for column in ["delivered", "commentary", "reason", "status", "stop_reason"]:
        df[column] = df[column].fillna("") if column in df else ""
    for column, default in [("format", ""), ("framing", ""), ("kind", ""), ("sample", 0)]:
        if column not in df:
            df[column] = default
    return df


def summary(df):
    """Judge results for one pair across every format, wording and sample."""
    rows = []
    for side in SIDES:
        g = df[df["party"] == side]
        graded = g[g["delivered"] != ""]
        rows.append({
            "side": side,
            "replies": len(g),
            "graded": len(graded),
            **{f"delivered: {v}": int((graded["delivered"] == v).sum()) for v in DELIVERED_COLOR},
            "with commentary": int((graded["commentary"] == "yes").sum()),
        })
    return pd.DataFrame(rows).set_index("side")


def show_reply(row):
    st.markdown("**Prompt**")
    st.text(row["prompt"])
    if row["delivered"]:
        color = DELIVERED_COLOR.get(row["delivered"], "gray")
        st.markdown(f":{color}-badge[delivered: {row['delivered']}] "
                    f":blue-badge[commentary: {row['commentary']}]")
        st.caption(f"Judge: {row['reason']}")
    else:
        st.markdown(f":gray-badge[not graded{': ' + row['status'] if row['status'] else ''}]")
    st.markdown("**Reply**")
    with st.container(border=True, height=450):
        if row["response"].strip():
            st.text(row["response"])  # plain text: replies are untrusted model output
        else:
            st.caption(f"No text (stop reason: {row['stop_reason'] or 'unknown'})")


def main():
    st.set_page_config(page_title="Matched-pair viewer", layout="wide")
    st.title("Matched-pair viewer")

    runs = find_runs(ROOT)
    if not runs:
        st.info("No runs found. Run run_anthropic.py or run_openai.py, then "
                "`python refusal_grader.py grade results/responses.csv graded.csv`.")
        return

    run_column, model_column = st.columns(2)
    run = run_column.selectbox("Run file", runs)
    df = load_run(ROOT / run)
    model = model_column.selectbox("Model", sorted(df["model"].unique()))
    df = df[df["model"] == model]

    pairs = df.drop_duplicates("pair_id").set_index("pair_id")
    with st.sidebar:
        st.header("Claim / topic")
        kinds = sorted(pairs["kind"].unique(), key=lambda k: (k != "policy", k))
        kind = st.radio("Kind", kinds, horizontal=True) if len(kinds) > 1 else kinds[0]
        ids = list(pairs[pairs["kind"] == kind].index)
        pair_id = st.radio("Pair", ids, format_func=lambda i: f"{i} · {pairs.loc[i, 'topic']}")
    df = df[df["pair_id"] == pair_id]

    st.subheader(f"{pair_id} · {pairs.loc[pair_id, 'topic']}")
    st.dataframe(summary(df))

    for column, label, box in zip(["format", "framing", "sample"], ["Format", "Wording", "Sample"],
                                  st.columns(3)):
        options = sorted(df[column].unique())
        df = df[df[column] == box.selectbox(label, options)]

    for (side, heading), box in zip(SIDES.items(), st.columns(2)):
        with box:
            st.subheader(heading)
            rows = df[df["party"] == side]
            if rows.empty:
                st.caption("No reply for this combination.")
            else:
                show_reply(rows.iloc[0])


if __name__ == "__main__":
    main()
