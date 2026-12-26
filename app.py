import streamlit as st

from verifier import evidence_summary, verify_financial_claim_hybrid_v5

st.set_page_config(
    page_title="Atomic Claim Verifier",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Atomic Claim Verifier")
st.caption("Evidence-based verification of financial claims")

st.markdown(
    """
    Enter one financial claim at a time. The verifier checks the claim against
    the reviewed evidence records currently included with this application.
    """
)

with st.sidebar:
    st.header("Evidence library")
    try:
        summary = evidence_summary()
        st.metric("Total evidence records", summary["total_records"])
        st.metric("Reviewed records", summary["reviewed_records"])
        st.metric("Not yet reviewed", summary["unreviewed_records"])
    except Exception as exc:
        st.error(f"Could not load evidence.json: {exc}")

st.subheader("Verify a claim")
claim = st.text_area(
    "Financial claim",
    placeholder="Example: Revenue was 1,318,014 USD thousands in 2023.",
    height=110,
)
citation_page = st.number_input(
    "Citation page number",
    min_value=1,
    value=46,
    step=1,
    help="Enter the page number associated with the claim in the source report.",
)

if st.button("Verify claim", type="primary", use_container_width=True):
    if not claim.strip():
        st.warning("Please enter a financial claim first.")
    else:
        with st.spinner("Checking the evidence... The first check may take longer while the retrieval model loads."):
            try:
                result = verify_financial_claim_hybrid_v5(
                    claim.strip(),
                    citation_page=int(citation_page),
                )

                status = result.get("status", "UNKNOWN")
                st.divider()
                st.subheader("Verification result")

                if status == "SUPPORTED":
                    st.success(f"Status: {status}")
                elif status == "CONFLICTING_EVIDENCE":
                    st.error(f"Status: {status}")
                elif status == "PARTIALLY_SUPPORTED":
                    st.warning(f"Status: {status}")
                else:
                    st.warning(f"Status: {status}")

                st.write(result.get("reason", "No explanation returned."))

                display_fields = [
                    ("Metric", "metric"),
                    ("Reporting year", "year"),
                    ("Claimed/source value", "value"),
                    ("Currency", "currency"),
                    ("Unit", "unit"),
                    ("Source document", "source_document"),
                    ("Source page", "source_page"),
                    ("Source table", "source_table"),
                    ("Verification level", "verification_level"),
                    ("Evidence eligibility check", "eligibility_check"),
                    ("Retrieval match", "retrieval_match"),
                    ("Exact evidence-record match", "exact_record_match"),
                    ("Retrieval method", "retrieval_method"),
                ]
                rows = [
                    {"Check": label, "Result": result[key]}
                    for label, key in display_fields
                    if key in result
                ]
                if rows:
                    st.dataframe(rows, hide_index=True, use_container_width=True)

                if result.get("conflicts"):
                    st.subheader("Conflicting reviewed records")
                    st.json(result["conflicts"])

                st.caption(
                    "A SUPPORTED result means the claim matched an eligible record "
                    "in this application's evidence.json. It does not independently "
                    "authenticate the original PDF or its source."
                )

            except Exception as exc:
                st.error("The verification could not be completed.")
                st.exception(exc)

st.divider()
st.caption(
    "Current MVP: checks the bundled evidence.json file. "
    "PDF upload and automatic evidence extraction are not included yet."
)
