#!/usr/bin/env python3
"""
Brain-vs-non-brain ROC AUC of every method on every evaluation dataset.

Inference only: the trained (emotion_study) classifiers are applied as in
scripts/eval_classifier.py, at the prediction windows of the Brain F1 tables:
5-min classifiers on the first 5 minutes, 50-min classifiers on the first 50
minutes (Emotion Study, Cue), and every classifier on the single 10-minute
window of EPIC. BoWav on Cue and EPIC uses the per-subject IDF reweighting of
icwaves.evaluation.utils.make_calibrate_idf_fn; the Emotion Study does not.
Only expert-labeled ICs are scored. The binary label is 1 iff the expert label
is Brain (class 0).

Scores (per IC):
    score        Continuous Brain score used for the AUC.
                 Logistic: Brain log-odds, log p0 - log(1 - p0), in float64,
                 computed from the logits X @ coef.T + intercept (the psd_autocorr
                 logistic predict_proba saturates to 0/1 in float32). With
                 majority vote, the per-segment log-softmax is summed over the
                 segments, and the log-odds is taken of the normalized sum.
                 Random forest: the aggregated Brain probability (below).
                 ICLabel: the Brain probability of noisy_labels.
    score_proba  Aggregated Brain probability exactly as in
                 compute_brain_F1_score_per_subject: predict_proba, and with
                 majority vote the normalized sum of the per-segment
                 log(predict_proba + 1e-12).
    y_pred       Deployed decision, the labels behind the published Brain F1:
                 predict (count pooling) or the mode of the per-segment predict
                 (majority vote); ICLabel: argmax of noisy_labels.

Metrics (results/auc_all_methods/metrics.csv), pooled over all expert ICs:
    auc, auc_se        AUC of `score`, and its bootstrap SE (2,000 IC resamples
                       with replacement, numpy default_rng(0); resamples with a
                       single class are redrawn).
    auc_proba          AUC of `score_proba`.
    spec_at_90_recall  Specificity (non-brain recall) at the first point of the
                       pooled ROC (decreasing threshold) with brain recall >=
                       0.90, i.e. the most stringent threshold reaching 90 %
                       recall; recall_at_thr is the recall reached there.
    deployed_recall, deployed_spec
                       Brain recall and specificity of y_pred.
    f1_reproduced      Whether the per-subject Brain F1 recomputed from y_pred
                       matches results/<dataset>/evaluation/<method>.csv.

Usage:
    python scripts/compute_auc_all_methods.py                      # all
    python scripts/compute_auc_all_methods.py --dataset epic --part classifiers
    python scripts/compute_auc_all_methods.py --dataset epic --part iclabel
    python scripts/compute_auc_all_methods.py --part metrics       # from saved scores
"""

import os

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["NUMEXPR_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"

import argparse
import gc
import sys
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy.special
import scipy.stats
from scipy.io import loadmat
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_classifier import (  # noqa: E402
    EPIC_PREDICTION_WINDOW,
    get_minutes_per_ic,
    load_train_config,
)
from icwaves.data.loading import get_feature_extractor, load_data_bundles  # noqa: E402
from icwaves.evaluation.config import EvalConfig  # noqa: E402
from icwaves.evaluation.evaluation import get_results_filepath, load_estimator  # noqa: E402
from icwaves.evaluation.iclabel import get_valid_iclabel_mask  # noqa: E402
from icwaves.evaluation.utils import (  # noqa: E402
    build_features_based_on_aggregation_method,
    get_base_results_filename,
    make_calibrate_idf_fn,
    sl2min,
)
from icwaves.feature_extractors.tfidf_rate_scaler import TfidfRateScaler  # noqa: E402
from icwaves.feature_extractors.utils import convert_segment_length  # noqa: E402

BRAIN = 0
DATASETS = ["emotion_study", "cue", "epic"]
FEATURE_EXTRACTORS = ["bowav", "psd_autocorr"]
CLASSIFIER_TYPES = ["logistic", "random_forest"]
VALIDATION_SEGMENT_LENS = [300, -1]
OUTDIR = ROOT / "results/auc_all_methods"
SCORES_DIR = OUTDIR / "scores"
N_BOOT = 2000
BOOT_SEED = 0
TARGET_RECALL = 0.90


def method_name(feature_extractor, classifier_type, sl):
    return f"{feature_extractor}_{classifier_type}_{sl2min(sl)}"


def prediction_window(eval_dataset, sl):
    """Prediction window (seconds) of the Brain F1 tables."""
    if eval_dataset == "epic":
        return float(EPIC_PREDICTION_WINDOW)
    return 300.0 if sl == 300 else 3000.0


def iclabel_windows(eval_dataset):
    if eval_dataset == "epic":
        return [float(EPIC_PREDICTION_WINDOW)]
    return [300.0, 3000.0]


def iclabel_name(eval_dataset, window):
    return "iclabel" if eval_dataset == "epic" else f"iclabel_{window / 60:g}min"


def save_scores(eval_dataset, name, **arrays):
    d = SCORES_DIR / eval_dataset
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"{name}.npz", **arrays)


# ---------------------------------------------------------------------------
# Per-subject IDF reweighting
# ---------------------------------------------------------------------------
class CachedIdfCalibration:
    """Same reweighting as make_calibrate_idf_fn, with the source/target BoWav
    loaded once (not once per subject) and only the scaler copied (not the whole
    pipeline, e.g. a random forest). check() asserts that it gives the same IDF
    as make_calibrate_idf_fn."""

    def __init__(self, config):
        self.config = config
        config_train = deepcopy(config)
        config_train.cmmn_filter = config_train.train_config.cmmn_filter
        base = get_base_results_filename(config_train)
        train_path = config.root / "data/emotion_study/bowav/train" / f"{base}.npz"
        with np.load(train_path, allow_pickle=True) as f:
            bowav_train = f["bowav"]
        bowav_train = bowav_train.reshape(-1, bowav_train.shape[-1])
        self.train_mean = np.mean(bowav_train, axis=0)
        test_path = config.root / f"data/{config.eval_dataset}/bowav/full" / f"{base}.npz"
        with np.load(test_path, allow_pickle=True) as f:
            self.bowav_full_test = f["bowav"]

    def scaler(self, pipeline, subj_mask):
        assert isinstance(pipeline["scaler"], TfidfRateScaler)
        test_mean = np.mean(self.bowav_full_test[subj_mask], axis=(0, 1))
        tf_ratio = np.divide(
            self.train_mean,
            test_mean,
            out=np.ones_like(self.train_mean),
            where=test_mean != 0,
        )
        idf = pipeline["scaler"].idf_ * np.sqrt(tf_ratio)
        scaler = deepcopy(pipeline["scaler"])
        scaler.idf_ = idf
        scaler._tfidf_transformer.idf_ = idf
        return scaler

    def check(self, pipeline, subj_mask):
        ref = make_calibrate_idf_fn(self.config)(pipeline, subj_mask)["scaler"]
        mine = self.scaler(pipeline, subj_mask)
        assert np.array_equal(ref.idf_, mine.idf_)
        assert np.array_equal(ref._tfidf_transformer.idf_, mine._tfidf_transformer.idf_)


# ---------------------------------------------------------------------------
# Classifiers
# ---------------------------------------------------------------------------
def setup_classifier(eval_dataset, feature_extractor, classifier_type, sl, srate):
    train_config = load_train_config(
        ROOT / "config/_private", classifier_type, feature_extractor, sl
    )
    config = EvalConfig(
        eval_dataset=eval_dataset,
        train_config=train_config,
        root=ROOT,
        cmmn_filter=None,
        minutes_per_ic=get_minutes_per_ic(eval_dataset),
    )
    clf, best_params = load_estimator(config.path_to_classifier[feature_extractor])
    agg = best_params["input_or_output_aggregation_method"]
    train_len = dict(best_params["training_segment_length"])
    # Same manual fix as scripts/eval_classifier.py (Cue: 500 Hz vs 256 Hz)
    if eval_dataset == "cue" and "psd_autocorr" in train_len:
        train_len["psd_autocorr"] = int(train_len["psd_autocorr"] / 256 * 500)
    window = prediction_window(eval_dataset, sl)
    window_length = config.window_length if feature_extractor == "bowav" else None
    val_len = convert_segment_length([window], feature_extractor, srate, window_length)[0]
    if agg == "majority_vote":
        assert val_len[feature_extractor] >= train_len[feature_extractor]
    calib = None
    if eval_dataset != "emotion_study" and feature_extractor == "bowav":
        calib = CachedIdfCalibration(config)
    feat_key = (agg, tuple(val_len.items()))
    if agg == "majority_vote":
        feat_key += (tuple(train_len.items()),)
    return dict(
        name=method_name(feature_extractor, classifier_type, sl),
        config=config,
        clf=clf,
        agg=agg,
        train_len=train_len,
        val_len=val_len,
        window=window,
        calib=calib,
        feat_key=feat_key,
        is_logistic=classifier_type == "logistic",
        results_csv=get_results_filepath(config),
    )


def score_subject(c, features, subj_mask, check_calibration):
    """Scores of one classifier on one subject's features (n_ts, n_seg, p)."""
    n_ts, n_seg, _ = features.shape
    F = np.vstack(features)
    model = c["clf"]
    if hasattr(model, "named_steps"):
        assert list(model.named_steps) == ["scaler", "clf"]
        if c["calib"] is not None:
            if check_calibration:
                c["calib"].check(model, subj_mask)
            scaler = c["calib"].scaler(model, subj_mask)
        else:
            scaler = model["scaler"]
        Xt = scaler.transform(F)
        final = model["clf"]
    else:
        Xt = F
        final = model
    assert final.classes_[BRAIN] == BRAIN
    if check_calibration and c["calib"] is None and hasattr(model, "named_steps"):
        assert np.array_equal(model.predict_proba(F), final.predict_proba(Xt))

    # Deployed path (compute_brain_F1_score_per_subject)
    y_pred = final.predict(Xt)
    proba = final.predict_proba(Xt)
    log_proba = np.log(proba + 1e-12)
    if c["agg"] == "majority_vote":
        y_pred = scipy.stats.mode(y_pred.reshape(-1, n_seg), axis=1)[0]
        log_proba = log_proba.reshape(n_ts, n_seg, -1).sum(axis=1)
        log_proba = log_proba - scipy.special.logsumexp(log_proba, axis=1, keepdims=True)
    log_proba = log_proba - scipy.special.logsumexp(log_proba, axis=1, keepdims=True)
    p_brain = np.exp(log_proba)[:, BRAIN]

    if c["is_logistic"]:
        Xd = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
        z = Xd.astype(np.float64) @ final.coef_.astype(np.float64).T + final.intercept_.astype(
            np.float64
        )
        if check_calibration:
            assert np.array_equal(np.argmax(final.decision_function(Xt), axis=1),
                                  final.predict(Xt))
        L = z - scipy.special.logsumexp(z, axis=1, keepdims=True)
        if c["agg"] == "majority_vote":
            L = L.reshape(n_ts, n_seg, -1).sum(axis=1)
        score = L[:, BRAIN] - scipy.special.logsumexp(np.delete(L, BRAIN, axis=1), axis=1)
    else:
        score = p_brain
    return np.ravel(y_pred), score, p_brain


def run_classifiers(eval_dataset, feature_extractor, timings):
    t0 = time.time()
    # The data bundles only depend on the dataset and feature extractor
    data_config = EvalConfig(
        eval_dataset=eval_dataset,
        train_config=load_train_config(
            ROOT / "config/_private", "logistic", feature_extractor, 300
        ),
        root=ROOT,
        cmmn_filter=None,
        minutes_per_ic=get_minutes_per_ic(eval_dataset),
    )
    data_bundles = load_data_bundles(data_config)
    db = data_bundles[feature_extractor]
    fe_dict = {feature_extractor: get_feature_extractor(feature_extractor, data_bundles)}
    X = {k: v.data for k, v in data_bundles.items()}
    if feature_extractor == "bowav" and getattr(db, "zero_window_mask", None) is not None:
        X["zero_window_mask"] = db.zero_window_mask
    t_load = time.time() - t0
    print(f"[{eval_dataset} {feature_extractor}] data loaded in {t_load:.0f} s", flush=True)

    clfs = [
        setup_classifier(eval_dataset, feature_extractor, ct, sl, db.srate)
        for ct in CLASSIFIER_TYPES
        for sl in VALIDATION_SEGMENT_LENS
    ]
    feat_keys = list(dict.fromkeys(c["feat_key"] for c in clfs))
    print(f"  {len(clfs)} classifiers, {len(feat_keys)} distinct feature sets", flush=True)
    out = {c["name"]: dict(y=[], y_pred=[], score=[], score_proba=[], subj=[]) for c in clfs}

    subj_ids = data_config.subj_ids
    t1 = time.time()
    for i, sid in enumerate(subj_ids):
        subj_mask = db.subj_ind == sid
        # Slice the subject's data before build_features_based_on_aggregation_method,
        # which copies all of X (identical results, much faster on EPIC)
        X_subj = {k: (v[subj_mask] if v is not None else None) for k, v in X.items()}
        feats = {}
        for key in feat_keys:
            c = next(c for c in clfs if c["feat_key"] == key)
            feats[key] = build_features_based_on_aggregation_method(
                fe_dict,
                X_subj,
                c["val_len"],
                c["train_len"],
                {feature_extractor: c["agg"]},
            )[feature_extractor]
        em = db.expert_label_mask[subj_mask].astype(bool)
        y = np.ravel(db.labels[subj_mask])[em]
        for c in clfs:
            y_pred, score, p_brain = score_subject(c, feats[c["feat_key"]], subj_mask, i == 0)
            o = out[c["name"]]
            o["y"].append(y)
            o["y_pred"].append(y_pred[em])
            o["score"].append(score[em])
            o["score_proba"].append(p_brain[em])
            o["subj"].append(np.full(em.sum(), sid))
        if (i + 1) % 100 == 0 or i + 1 == len(subj_ids):
            print(f"  subject {i + 1}/{len(subj_ids)} ({time.time() - t1:.0f} s)", flush=True)

    for c in clfs:
        arrays = {k: np.concatenate(v) for k, v in out[c["name"]].items()}
        save_scores(
            eval_dataset,
            c["name"],
            **arrays,
            window_seconds=c["window"],
            results_csv=str(c["results_csv"].relative_to(ROOT)),
            agg=c["agg"],
        )
    timings.append(
        dict(
            dataset=eval_dataset,
            step=feature_extractor,
            load_s=round(t_load, 1),
            inference_s=round(time.time() - t1, 1),
            total_s=round(time.time() - t0, 1),
        )
    )
    del X, X_subj, data_bundles, db
    gc.collect()


# ---------------------------------------------------------------------------
# ICLabel
# ---------------------------------------------------------------------------
def run_iclabel(eval_dataset, timings):
    t0 = time.time()
    subj_ids = EvalConfig.subj_ids.fget(SimpleNamespace(eval_dataset=eval_dataset))
    for window in iclabel_windows(eval_dataset):
        subdir = ROOT / f"data/{eval_dataset}/ICLabels/IC_labels_at_{window:.1f}_seconds"
        files = list(subdir.glob("*.mat"))
        num_digits = len(str(max(int(f.stem.split("-")[1]) for f in files)))
        y_all, pred_all, score_all, subj_all = [], [], [], []
        n_nan_ics = 0
        n_nan_rows = 0
        for sid in subj_ids:
            data = loadmat(subdir / f"subj-{sid:0{num_digits}}.mat")
            expert = data["expert_label_mask"].flatten().astype(bool)
            labels = np.ravel(data["labels"] - 1)
            noisy = data["noisy_labels"]
            valid = get_valid_iclabel_mask(noisy)
            n_nan_rows += (~valid).sum()
            n_nan_ics += (expert & ~valid).sum()
            m = expert & valid
            y_all.append(labels[m])
            pred_all.append(np.argmax(noisy[m], axis=1))
            score_all.append(noisy[m, BRAIN].astype(np.float64))
            subj_all.append(np.full(m.sum(), sid))
        name = iclabel_name(eval_dataset, window)
        print(
            f"[{eval_dataset} {name}] NaN noisy_labels rows: {n_nan_rows} "
            f"({n_nan_ics} expert-labeled, excluded)",
            flush=True,
        )
        score = np.concatenate(score_all)
        save_scores(
            eval_dataset,
            name,
            y=np.concatenate(y_all),
            y_pred=np.concatenate(pred_all),
            score=score,
            score_proba=score,
            subj=np.concatenate(subj_all),
            window_seconds=window,
            results_csv=f"results/{eval_dataset}/evaluation/ICLabel.csv",
            agg="none",
            n_nan_rows=n_nan_rows,
            n_nan_expert_ics=n_nan_ics,
        )
    timings.append(
        dict(dataset=eval_dataset, step="iclabel", load_s=np.nan, inference_s=np.nan,
             total_s=round(time.time() - t0, 1))
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def bootstrap_se(yb, score, rng_idx):
    aucs = [roc_auc_score(yb[idx], score[idx]) for idx in rng_idx]
    return float(np.std(aucs, ddof=1))


def bootstrap_indices(yb, n_boot=N_BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    n = len(yb)
    out = []
    while len(out) < n_boot:
        idx = rng.integers(0, n, n)
        if yb[idx].min() == yb[idx].max():
            continue
        out.append(idx)
    return out


def spec_at_recall(yb, score, target=TARGET_RECALL):
    fpr, tpr, thr = roc_curve(yb, score, drop_intermediate=False)
    i = int(np.argmax(tpr >= target - 1e-12))
    return 1 - fpr[i], tpr[i], thr[i]


def check_f1(d, eval_dataset):
    """Compare per-subject Brain F1 from y_pred to the published per-subject CSV."""
    csv = ROOT / str(d["results_csv"])
    ref = pd.read_csv(csv)
    window_min = float(d["window_seconds"]) / 60
    ref = ref[np.isclose(ref["Prediction window [minutes]"], window_min)]
    ref = ref.set_index("Subject ID")["Brain F1 score"]
    y, y_pred, subj = d["y"], d["y_pred"], d["subj"]
    mine = {}
    for sid in np.unique(subj):
        m = subj == sid
        mine[int(sid)] = f1_score(y[m], y_pred[m], labels=[BRAIN], average=None).item()
    mine = pd.Series(mine)
    same_subjects = set(mine.index) == set(ref.index)
    max_diff = (
        float(np.max(np.abs(mine.sort_index().values - ref.sort_index().values)))
        if same_subjects
        else np.nan
    )
    ok = bool(same_subjects and max_diff < 1e-9)
    return ok, max_diff, len(ref), float(mine.mean()), float(mine.std())


def compute_metrics(datasets):
    rows = []
    for eval_dataset in datasets:
        d_dir = SCORES_DIR / eval_dataset
        if not d_dir.exists():
            continue
        boot_cache = {}
        for f in sorted(d_dir.glob("*.npz")):
            with np.load(f, allow_pickle=False) as z:
                d = {k: z[k] for k in z.files}
            yb = (d["y"] == BRAIN).astype(int)
            key = (len(yb), yb.tobytes())
            if key not in boot_cache:
                boot_cache[key] = bootstrap_indices(yb)
            score = d["score"].astype(np.float64)
            auc = roc_auc_score(yb, score)
            auc_proba = roc_auc_score(yb, d["score_proba"].astype(np.float64))
            spec90, rec_thr, thr90 = spec_at_recall(yb, score)
            pred_brain = d["y_pred"] == BRAIN
            ok, max_diff, n_ref, f1_mean, f1_std = check_f1(d, eval_dataset)
            rows.append(
                dict(
                    dataset=eval_dataset,
                    method=f.stem,
                    window_min=float(d["window_seconds"]) / 60,
                    n_ics=len(yb),
                    n_subjects=len(np.unique(d["subj"])),
                    brain_prevalence=yb.mean(),
                    auc=auc,
                    auc_se=bootstrap_se(yb, score, boot_cache[key]),
                    auc_proba=auc_proba,
                    spec_at_90_recall=spec90,
                    recall_at_thr=rec_thr,
                    thr_at_90_recall=thr90,
                    deployed_recall=pred_brain[yb == 1].mean(),
                    deployed_spec=(~pred_brain[yb == 0]).mean(),
                    f1_mean=f1_mean,
                    f1_std=f1_std,
                    f1_reproduced=ok,
                    f1_max_abs_diff=max_diff,
                    f1_ref_subjects=n_ref,
                    n_score_ties=len(score) - len(np.unique(score)),
                    agg=str(d["agg"]),
                )
            )
            print(
                f"{eval_dataset:13s} {f.stem:28s} AUC {auc:.4f}+-{rows[-1]['auc_se']:.4f} "
                f"proba {auc_proba:.4f} spec@90 {spec90:.3f} dep R/S "
                f"{rows[-1]['deployed_recall']:.3f}/{rows[-1]['deployed_spec']:.3f} "
                f"F1 {f1_mean:.3f}+-{f1_std:.3f} reproduced={ok}",
                flush=True,
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--dataset", action="append", choices=DATASETS)
    parser.add_argument(
        "--part", choices=["all", "classifiers", "iclabel", "metrics"], default="all"
    )
    parser.add_argument("--feature-extractor", action="append", choices=FEATURE_EXTRACTORS)
    args = parser.parse_args()
    datasets = args.dataset or DATASETS
    feature_extractors = args.feature_extractor or FEATURE_EXTRACTORS
    OUTDIR.mkdir(parents=True, exist_ok=True)

    timings = []
    for eval_dataset in datasets:
        if args.part in ("all", "classifiers"):
            for fe in feature_extractors:
                run_classifiers(eval_dataset, fe, timings)
        if args.part in ("all", "iclabel"):
            run_iclabel(eval_dataset, timings)
    if timings:
        tfile = OUTDIR / "timings.csv"
        t = pd.DataFrame(timings)
        if tfile.exists():
            prev = pd.read_csv(tfile)
            keys = set(zip(t["dataset"], t["step"]))
            prev = prev[[k not in keys for k in zip(prev["dataset"], prev["step"])]]
            t = pd.concat([prev, t], ignore_index=True)
        t.to_csv(tfile, index=False)
        print(t.to_string(index=False))

    # Metrics over every dataset with saved scores
    t0 = time.time()
    metrics = compute_metrics(DATASETS)
    metrics.to_csv(OUTDIR / "metrics.csv", index=False)
    print(f"wrote {OUTDIR / 'metrics.csv'} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
