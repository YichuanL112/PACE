from generation.engine.pipeline import Pipeline


class PACEPipeline(Pipeline):
    """Pipeline for PACE; also records the PACE hyperparameters in the run summary."""

    summary_model_keys = (
        "route_dropout_prob",
        "max_summary_inject_scale",
        "max_c2_bias_scale",
        "conflict_suppress_scale",
        "visibility_summary_scale",
        "visibility_context_scale",
        "visibility_role_scale",
        "visibility_local_boost",
        "same_c1_loss_match_boost",
        "same_c1_loss_dual_match_boost",
    )
