def build_feature_frame(subscribers, recharge_features):
    """Combine subscriber data with recharge-based features."""

    features = subscribers.merge(
        recharge_features,
        on="subscriber_id",
        how="left"
    )

    features[["n_success_6m", "n_failed_6m"]] = (
        features[["n_success_6m", "n_failed_6m"]].fillna(0)
    )

    return features