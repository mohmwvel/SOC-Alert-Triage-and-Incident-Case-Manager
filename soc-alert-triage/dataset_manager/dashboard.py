"""Streamlit panel for dataset and experiment status."""

from __future__ import annotations

from pathlib import Path

from dataset_manager.storage import default_store_dir


def render_dataset_manager(store_dir: Path | None = None) -> None:
    import pandas as pd
    import streamlit as st

    from dataset_manager.baseline import snapshot_baseline
    from dataset_manager.catalog import initialize_store
    from dataset_manager.status import read_status

    store = Path(store_dir) if store_dir is not None else default_store_dir()
    st.subheader("Dataset Manager")
    st.caption(
        "Discovery, validation, and experimental training write only to dataset_manager_store. "
        "Approval records a decision and does not replace the live detector."
    )
    initialize_store(store)
    baseline = snapshot_baseline(store)
    status = read_status(store)

    if baseline.get("sha256"):
        st.success(f"Immutable live-model baseline {baseline['sha256']}")
        st.caption(baseline.get("model_path") or "")
    else:
        st.info("No live model file was found to snapshot.")

    st.markdown("**Approved sources**")
    st.dataframe(
        pd.DataFrame(status["sources"])[
            ["source_id", "publisher", "official_page", "schema_family", "allowed_use"]
        ] if status["sources"] else pd.DataFrame(),
        hide_index=True,
        width="stretch",
    )
    st.markdown("**Datasets**")
    st.dataframe(pd.DataFrame(status["datasets"]), hide_index=True, width="stretch")
    st.markdown("**Files and roles**")
    st.dataframe(pd.DataFrame(status["files"]), hide_index=True, width="stretch")

    column_a, column_b = st.columns(2)
    if column_a.button("Discover local CIC-IDS2017", key="dm_discover"):
        from dataset_manager.discover import discover_local_cic

        with st.spinner("Hashing local CIC-IDS2017 files..."):
            result = discover_local_cic(store)
        st.success(f"Discovery status: {result['status']} ({len(result['files'])} files)")
        st.rerun()

    dataset_ids = [row["dataset_id"] for row in status["datasets"]]
    selected = st.selectbox("Dataset", dataset_ids or ["none"], key="dm_dataset")
    if column_b.button("Validate dataset", key="dm_validate", disabled=not dataset_ids):
        from dataset_manager.validate import validate_dataset

        with st.spinner("Validating dataset..."):
            result = validate_dataset(store, selected, sample_rows_per_file=1000)
        st.success(f"Validation status: {result['status']}")
        st.rerun()

    map_column, train_column = st.columns(2)
    if map_column.button("Build feature map", key="dm_map", disabled=not dataset_ids):
        from dataset_manager.features import map_dataset_features

        result = map_dataset_features(store, selected)
        st.success(f"Feature map status: {result['status']}")
        st.rerun()

    estimators = train_column.number_input(
        "Trees", min_value=2, max_value=80, value=20, step=1, key="dm_trees"
    )
    per_class = train_column.number_input(
        "Rows per class", min_value=20, max_value=20000, value=2000, step=20, key="dm_limit"
    )
    if st.button("Train experimental model", key="dm_train", disabled=not dataset_ids):
        from dataset_manager.train import train_experiment

        with st.spinner("Training on the train split and selecting on validation; test is locked"):
            result = train_experiment(
                store,
                selected,
                n_estimators=int(estimators),
                per_class_limit=int(per_class),
            )
        st.success(
            f"Experiment {result['experiment_id']} selected {result['selected_candidate']}. "
            "Test data was not opened. The live detector was not replaced."
        )
        st.rerun()

    evaluate_column, approval_note_column = st.columns(2)
    evaluated_ids = [
        row["experiment_id"]
        for row in status["experiments"]
        if row["status"] == "trained"
    ]
    chosen_evaluate = evaluate_column.selectbox(
        "Trained experiment",
        evaluated_ids or ["none"],
        key="dm_evaluate",
    )
    if evaluate_column.button(
        "Evaluate held-out test once",
        key="dm_evaluate_button",
        disabled=not evaluated_ids,
        help="Explicitly opens the protected Thursday-Friday test split. It is not used for selection.",
    ):
        from dataset_manager.evaluate import evaluate_experiment

        with st.spinner("Opening the held-out test split once..."):
            result = evaluate_experiment(store, chosen_evaluate)
        st.success(
            f"Test evaluation recorded for {chosen_evaluate}. "
            f"F1={result['metrics']['f1']:.4f}"
        )
        st.json(result)
        st.rerun()

    if status["feature_maps"]:
        with st.expander("Feature decisions"):
            st.dataframe(pd.DataFrame(status["feature_maps"]), hide_index=True, width="stretch")
    if status["validations"]:
        with st.expander("Validation history"):
            st.dataframe(pd.DataFrame(status["validations"]), hide_index=True, width="stretch")

    st.markdown("**Experiments**")
    st.dataframe(pd.DataFrame(status["experiments"]), hide_index=True, width="stretch")
    st.markdown("**Model comparison**")
    st.caption("Selection uses validation rows. Test rows are held out.")
    st.dataframe(pd.DataFrame(status["metrics"]), hide_index=True, width="stretch")
    st.markdown("**Model versions**")
    st.dataframe(pd.DataFrame(status["model_versions"]), hide_index=True, width="stretch")

    experiment_ids = [row["experiment_id"] for row in status["experiments"] if row["status"] == "evaluated"]
    chosen_experiment = st.selectbox(
        "Evaluated experiment",
        experiment_ids or ["none"],
        key="dm_experiment",
    )
    request_column, approve_column = st.columns(2)
    if request_column.button("Request approval", key="dm_request", disabled=not experiment_ids):
        from dataset_manager.approve import request_approval

        request = request_approval(store, chosen_experiment)
        st.success(f"Request {request['request_id']} is {request['decision']}")
        st.rerun()
    if approve_column.button("Approve experiment", key="dm_approve", disabled=not experiment_ids):
        from dataset_manager.approve import approve

        decision = approve(store, chosen_experiment)
        st.success("Approval recorded. installed=false. The live model file was not changed.")
        st.json(decision)
        st.rerun()

    st.markdown("**Approval requests**")
    st.dataframe(pd.DataFrame(status["promotions"]), hide_index=True, width="stretch")
    if any(row["decision"] == "approved" for row in status["promotions"]):
        st.warning("An experiment is approved for the record only. It is not the active detector.")
