from __future__ import annotations

from dataclasses import asdict


class LearnedPolicyController:
    def __init__(self, config: dict):
        from src.bandit import load_bandit
        from src.predictor import load_model
        self.config = config
        self.bundle = load_bandit(config["model_path"])
        self.method = config.get("method") or self.bundle["selected"]
        self.selector = self.bundle[self.method]
        self.normalizer = self.bundle["normalizer"]
        self.predictor_bundle = load_model(config["predictor_path"])

    def augment(self, features: dict) -> dict:
        import math
        from src.features import vectorize
        from src.predictor import predict_bundle
        result = dict(features)
        input_tokens = max(0.0, math.expm1(float(result["input_tokens_log1p"])))
        predicted = predict_bundle(
            self.predictor_bundle,
            vectorize(result),
            input_tokens=input_tokens,
            load=float(result.get("load_max") or 0.0),
        )
        result["calibrated_predicted_ttft_ratio"] = predicted / 523.0
        return result

    def choose(self, request_id: str, feature_vector, healthy_workers: int) -> dict:
        from src.online_guard import guarded_action
        context = self.normalizer.transform([feature_vector])[0]
        learned_action, confidence, scores = self.selector.choose(context)
        guard = guarded_action(
            mode=self.config.get("mode", "shadow"), request_id=request_id,
            learned_action=learned_action, confidence=confidence,
            fallback=self.config.get("fallback_policy", "round_robin"),
            canary_fraction=float(self.config.get("canary_fraction", 0.0)),
            confidence_threshold=float(self.config.get("confidence_threshold", 0.0)),
            healthy_workers=healthy_workers,
        )
        return {**asdict(guard), "confidence": confidence, "scores": scores,
                "method": self.method, "normalized_context": context.tolist()}
