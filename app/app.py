"""Optional Streamlit + Plotly exploration app (Section 13, implemented after Phase 4)."""

import streamlit as st


def main() -> None:
    st.set_page_config(page_title="Solar Wind Anomaly Explorer", layout="wide")
    st.title("Solar Wind Anomaly Explorer")
    st.info(
        "Phase 1 (acquisition, preprocessing, and quality control) is active. "
        "Interactive anomaly overlays will populate once detection phases run."
    )


if __name__ == "__main__":
    main()
