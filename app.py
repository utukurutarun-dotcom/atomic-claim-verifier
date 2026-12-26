import streamlit as st
import pandas as pd

from verifier import verify_financial_claim_hybrid_v5, evidence_summary

st.set_page_config(
    page_title="Atomic Claim Verifier",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Atomic Claim Verifier")
st.caption("Evidence-based verification of financial claims")

st.info(
    "This MVP verifies claims against the evidence records currently stored in "
    "`evidence.json`. It does not yet accept or extract new PDF files."
)

with st.sidebar:
    st.header("About this MVP")
    st.write("**Verification engine:** V5")
    st.write("**Retrieval:** FAISS + BM25 hybrid retrieval")
    st.write("**Evidence store:** evidence.json")
    st.warning(
        "A SUPPORTED result means the claim matches an eligible stored evidence "
        "record. It is not independent authentication of the original PDF."
    )

st.subheader("Enter a financial claim")
claim_text = st.text_area(
    "Claim",
    placeholder="Example: Revenue was 1,318,014 USD thousands in 2023.",
    height=110,
)
citation_page = st.number_input(
    "Citation page (optional; enter 0 if you do not have one)",
    min_value=0,
    value=0,
    step=1,
    help="Use 0 when the claim does not include a page citation.",
)

verify_clicked = st.button("🔍 Verify Claim", type="primary", use_container_width=True)

if verify_clicked:
    if not claim_text.strip():
        st.error("Please enter a financial claim first.")
    else:
        try:
            with st.spinner("Retrieving evidence and checking the claim..."):
                page_arg = int(citation_page) if citation_page > 0 else None
                result = verify_financial_claim_hybrid_v5(
                    claim_text.strip(),
                    citation_page=page_arg,
                )

            if isinstance(result, dict):
                status = result.get("status", "UNKNOWN")
                reason = result.get("reason", result.get("message", "No explanation returned."))
                st.subheader("Verification result")

                if status == "SUPPORTED":
                    st.success(f"Status: {status}")
                elif status in ("CONFLICTING_EVIDENCE", "CONFLICTING"):
                    st.error(f"Status: {status}")
                elif status in ("PARTIALLY_SUPPORTED",):
                    st.warning(f"Status: {status}")
                else:
                    st.info(f"Status: {status}")

                st.write("**Reason:**", reason)

                # Show returned result fields without assuming every optional key exists.
                display_data = {
                    key: value
                    for key, value in result.items()
                    if key not in ("status", "reason", "message")
                }
                if display_data:
                    st.markdown("**Evidence and verification details**")
                    st.json(display_data)
            else:
                st.subheader("Verification result")
                st.write(result)

        except Exception as exc:
            st.error("The verification could not be completed.")
            st.exception(exc)
            st.caption(
                "Check that verifier.py, evidence.json, and requirements.txt "
                "are in the same GitHub repository folder."
            )

st.divider()
st.subheader("Evidence store summary")

try:
    summary = evidence_summary()
    if isinstance(summary, dict):
        metric_cols = st.columns(min(max(len(summary), 1), 4))
        for index, (label, value) in enumerate(summary.items()):
            with metric_cols[index % len(metric_cols)]:
                st.metric(label.replace("_", " ").title(), value)
    else:
        st.write(summary)
except Exception as exc:
    st.warning("Evidence summary is not available yet.")
    st.caption(str(exc))

st.caption("Atomic Claim Verifier · MVP · V5 verification logic")
