"""
agent_core.py
  1. data cleaning + the two ML models (same steps and seed as the demo notebook)
  2. the 7 real agent tools (same as the notebook) + 7 "decoy" tools for the experiment
  3. the agent loop, talking to a local LLM through Ollama

needed bc run_experiments.py imports this file.
"""

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sys
import matplotlib
if "ipykernel" not in sys.modules:   # no pop-up windows during the overnight run (charts still show in Jupyter)
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score)

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "data" / "diabetic_data.csv"
CHART_DIR = HERE / "outputs" / "experiment_charts"

RANDOM_STATE = 25

# ---------------------------------------------------------------------------------------------
# 1. DATA + MODELS (copied from notebook sections 1 and 2)
# ---------------------------------------------------------------------------------------------

MED_COLS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
            "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol",
            "troglitazone", "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin",
            "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]

NUMERIC = ["age_years", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses", "num_diabetes_meds"]
CATEGORICAL = ["gender", "race", "admission_type", "admission_source", "discharge_to", "primary_diagnosis",
               "medical_specialty", "A1C_result", "max_glucose", "insulin", "med_change", "on_diabetes_med"]
FEATURES = NUMERIC + CATEGORICAL
MODEL_NAMES = ["logistic_regression", "gradient_boosting"]


def icd9_group(code):
    if pd.isna(code):
        return "Missing"
    if code.startswith(("V", "E")):
        return "Other"
    c = float(code)
    if 390 <= c <= 459 or int(c) == 785: return "Circulatory"
    if 460 <= c <= 519 or int(c) == 786: return "Respiratory"
    if 520 <= c <= 579 or int(c) == 787: return "Digestive"
    if int(c) == 250:                    return "Diabetes"
    if 800 <= c <= 999:                  return "Injury"
    if 710 <= c <= 739:                  return "Musculoskeletal"
    if 580 <= c <= 629 or int(c) == 788: return "Genitourinary"
    if 140 <= c <= 239:                  return "Neoplasms"
    return "Other"


def group_ids(series, mapping, default="Other/Unknown"):
    out = pd.Series(default, index=series.index)
    for label, ids in mapping.items():
        out[series.isin(ids)] = label
    return out


# filled in by setup()
raw = patients = X_train = X_test = y_train = y_test = None
idx_train = idx_test = None
models, test_scores, metrics = {}, {}, {}
test_patients = lr_coefs = None
TEST_IDS = set()
_importance_cache = {}


def setup(verbose=True):
    """Load + clean the data and train both models. Takes about 30-60 seconds."""
    global raw, patients, X_train, X_test, y_train, y_test, idx_train, idx_test
    global models, test_scores, metrics, test_patients, lr_coefs, TEST_IDS

    np.random.seed(RANDOM_STATE)
    raw = pd.read_csv(DATA_PATH, na_values="?", keep_default_na=False, low_memory=False)

    df = raw.copy()
    df = df[~df["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
    df = df[df["gender"] != "Unknown/Invalid"]
    df["readmit_30"] = (df["readmitted"] == "<30").astype(int)

    patients = pd.DataFrame({
        "encounter_id":       df["encounter_id"],
        "age_years":          df["age"].str.extract(r"\[(\d+)-")[0].astype(int) + 5,
        "gender":             df["gender"],
        "race":               df["race"].fillna("Unknown"),
        "admission_type":     group_ids(df["admission_type_id"], {"Emergency": [1], "Urgent": [2], "Elective": [3]}),
        "admission_source":   group_ids(df["admission_source_id"], {"Emergency Room": [7], "Referral": [1, 2, 3],
                                                                    "Transfer": [4, 5, 6, 10, 18, 22, 25, 26]}),
        "discharge_to":       group_ids(df["discharge_disposition_id"], {
                                  "Home": [1], "Home with health services": [6, 8],
                                  "Skilled nursing / long-term care": [3, 4, 15, 23, 24],
                                  "Other inpatient / rehab facility": [2, 5, 9, 10, 22, 27, 28, 29, 30],
                                  "Left against medical advice": [7]}),
        "time_in_hospital":   df["time_in_hospital"],
        "num_lab_procedures": df["num_lab_procedures"],
        "num_procedures":     df["num_procedures"],
        "num_medications":    df["num_medications"],
        "number_outpatient":  df["number_outpatient"],
        "number_emergency":   df["number_emergency"],
        "number_inpatient":   df["number_inpatient"],
        "number_diagnoses":   df["number_diagnoses"],
        "primary_diagnosis":  df["diag_1"].apply(icd9_group),
        "medical_specialty":  df["medical_specialty"].fillna("Unknown"),
        "A1C_result":         df["A1Cresult"].replace("None", "Not tested"),
        "max_glucose":        df["max_glu_serum"].replace("None", "Not tested"),
        "insulin":            df["insulin"],
        "num_diabetes_meds":  (df[MED_COLS] != "No").sum(axis=1),
        "med_change":         df["change"].map({"Ch": "Yes", "No": "No"}),
        "on_diabetes_med":    df["diabetesMed"],
        "readmit_30":         df["readmit_30"],
    }).reset_index(drop=True)

    top_specs = patients["medical_specialty"].value_counts().index[:8]
    patients.loc[~patients["medical_specialty"].isin(top_specs), "medical_specialty"] = "Other"

    X = patients[FEATURES]
    y = patients["readmit_30"]
    X_encoded = pd.get_dummies(X, columns=CATEGORICAL, dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    idx_train = X_train.index.to_numpy()
    idx_test = X_test.index.to_numpy()

    scaler = StandardScaler().fit(X_train[NUMERIC])
    X_train = X_train.copy(); X_test = X_test.copy()
    X_train[NUMERIC] = scaler.transform(X_train[NUMERIC])
    X_test[NUMERIC] = scaler.transform(X_test[NUMERIC])

    lr = LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced").fit(X_train, y_train)
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                        random_state=RANDOM_STATE).fit(X_train, y_train)
    models = {"logistic_regression": lr, "gradient_boosting": gb}

    metrics = {}
    for name, model in models.items():
        p = model.predict_proba(X_test)[:, 1]
        test_scores[name] = p
        pred = (p >= np.quantile(p, 0.80)).astype(int)
        metrics[name] = {
            "AUC": round(roc_auc_score(y_test, p), 3),
            "accuracy": round(accuracy_score(y_test, pred), 3),
            "balanced_accuracy": round(balanced_accuracy_score(y_test, pred), 3),
            "precision": round(precision_score(y_test, pred), 3),
            "recall": round(recall_score(y_test, pred), 3),
            "f1": round(f1_score(y_test, pred), 3),
            "readmissions_caught_in_top_20pct": round(y_test[pred == 1].sum() / y_test.sum(), 3),
            "readmit_rate_in_top_20pct": round(y_test[pred == 1].mean(), 3),
            "overall_readmit_rate": round(y_test.mean(), 3),
        }

    test_patients = patients.iloc[idx_test].copy()
    test_patients["risk_score"] = test_scores["gradient_boosting"]
    test_patients["risk_percentile"] = test_patients["risk_score"].rank(pct=True).mul(100).round(1)
    lr_coefs = pd.Series(lr.coef_[0], index=X_train.columns)
    TEST_IDS = set(test_patients["encounter_id"].astype(int))

    get_feature_importance("gradient_boosting", 5)    # pre-compute the slow part once

    if verbose:
        print(f"Data ready: {len(patients):,} patients, train {len(idx_train):,} / test {len(idx_test):,}")
        for name, m in metrics.items():
            print(f"  {name}: AUC {m['AUC']}")


def true_top_ids(n=5):
    """The real top-n highest-risk test patients (used to score the agent's answer)."""
    return [int(i) for i in test_patients.nlargest(n, "risk_score")["encounter_id"]]


# ---------------------------------------------------------------------------------------------
# 2a. THE 7 REAL TOOLS (same as the notebook; the plot tool saves without showing)
# ---------------------------------------------------------------------------------------------

def describe_dataset():
    return {
        "raw_encounters": int(len(raw)),
        "patients_after_cleaning": int(len(patients)),
        "cleaning_steps": ["removed deaths/hospice discharges", "kept first encounter per patient",
                           "dropped weight & payer_code (mostly missing)", "grouped ICD-9 codes into categories"],
        "target": "readmit_30 = 1 if readmitted within 30 days",
        "overall_30day_readmission_rate": round(float(patients["readmit_30"].mean()), 4),
        "numeric_features": NUMERIC,
        "categorical_features": {c: sorted(patients[c].unique().tolist()) for c in CATEGORICAL},
        "train_size": int(len(idx_train)), "test_size": int(len(idx_test)),
    }


def readmission_rate_by(feature):
    col = patients[feature]
    if feature in NUMERIC and col.nunique() > 8:
        binned = pd.qcut(col, q=5, duplicates="drop")
        if binned.nunique() >= 3:
            col = binned
        else:
            cap = max(int(col.quantile(0.97)), 2)
            col = col.clip(upper=cap)

    g = patients.groupby(col, observed=True)["readmit_30"].agg(patients="count", readmission_rate="mean")

    def label(v):
        if isinstance(v, pd.Interval):
            return f"{int(np.floor(v.left)) + 1}-{int(v.right)}"
        if feature in NUMERIC and v == g.index.max() and patients[feature].max() > v:
            return f"{v}+"
        return str(v)

    g.index = [label(v) for v in g.index]
    g["readmission_rate"] = g["readmission_rate"].round(4)
    return {"feature": feature, "overall_rate": round(float(patients["readmit_30"].mean()), 4),
            "groups": g.rename_axis("group").reset_index().to_dict(orient="records")}


def evaluate_model(model_type):
    return {"model": model_type, **metrics[model_type],
            "note": "AUC 0.5 = random, 1.0 = perfect. Published models on this data reach ~0.65-0.70."}


def get_feature_importance(model_type, top_n):
    if model_type == "logistic_regression":
        top = lr_coefs.reindex(lr_coefs.abs().sort_values(ascending=False).index[:top_n])
        return {"model": model_type, "interpretation": "odds ratio >1 raises risk, <1 lowers it "
                "(numeric features: per 1 standard deviation increase)",
                "features": [{"feature": f, "odds_ratio": round(float(np.exp(c)), 3)} for f, c in top.items()]}

    if "gb" not in _importance_cache:
        rng = np.random.default_rng(RANDOM_STATE)
        Xs = X_test.sample(n=min(8000, len(X_test)), random_state=RANDOM_STATE)
        ys = y_test.iloc[X_test.index.get_indexer(Xs.index)]
        base = roc_auc_score(ys, models["gradient_boosting"].predict_proba(Xs)[:, 1])
        drops = {}
        for f in FEATURES:
            cols = [c for c in Xs.columns if c == f or c.startswith(f + "_")]
            Xp = Xs.copy()
            Xp[cols] = Xp[cols].values[rng.permutation(len(Xp))]
            drops[f] = base - roc_auc_score(ys, models["gradient_boosting"].predict_proba(Xp)[:, 1])
        _importance_cache["gb"] = pd.Series(drops).sort_values(ascending=False)

    top = _importance_cache["gb"].head(top_n)
    return {"model": model_type, "interpretation": "AUC drop when the feature is shuffled (bigger = more important)",
            "features": [{"feature": f, "auc_drop": round(float(v), 4)} for f, v in top.items()]}


def list_high_risk_patients(n):
    cols = ["encounter_id", "risk_score", "age_years", "primary_diagnosis", "number_inpatient", "discharge_to", "readmit_30"]
    top = test_patients.nlargest(n, "risk_score")[cols].round({"risk_score": 3})
    return {"patients": top.to_dict(orient="records"),
            "note": "readmit_30 is the actual outcome (known only because this is historical test data)"}


def get_patient_profile(encounter_id):
    match = test_patients[test_patients["encounter_id"] == encounter_id]
    if match.empty:
        raise ValueError(f"encounter_id {encounter_id} not found in the test set")
    row = match.iloc[0]
    x = X_test.loc[match.index[0]]
    contrib = (lr_coefs * (x - X_train.mean())).sort_values()
    contrib.index = [f if f in NUMERIC or x[f] == 1 else f"NOT {f}" for f in contrib.index]
    return {
        "encounter_id": int(encounter_id),
        "risk_score": round(float(row["risk_score"]), 3),
        "risk_percentile": float(row["risk_percentile"]),
        "baseline_readmission_rate": round(float(patients["readmit_30"].mean()), 3),
        "record": {f: (row[f].item() if hasattr(row[f], "item") else row[f]) for f in FEATURES},
        "top_factors_increasing_risk": [{"feature": f, "contribution": round(float(v), 3)} for f, v in contrib[::-1][:6].items()],
        "top_factors_decreasing_risk": [{"feature": f, "contribution": round(float(v), 3)} for f, v in contrib[:3].items()],
        "actual_outcome_readmitted_30d": int(row["readmit_30"]),
    }


def plot_readmission_rate(feature):
    data = readmission_rate_by(feature)
    g = pd.DataFrame(data["groups"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(g["group"].astype(str), g["readmission_rate"] * 100, color="#96c3eb")
    ax.axhline(data["overall_rate"] * 100, color="#b8255f", ls="--", label=f"overall {data['overall_rate']:.1%}")
    ax.set(title=f"30-day readmission rate by {feature}", ylabel="Readmission rate (%)")
    ax.legend(); plt.xticks(rotation=30, ha="right"); plt.tight_layout()
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    path = CHART_DIR / f"readmission_by_{feature}.png"
    fig.savefig(path); plt.close(fig)
    return {"chart_saved_to": str(path.relative_to(HERE)), **data}


# ---------------------------------------------------------------------------------------------
# 2b. THE 7 DECOY TOOLS
# Each one is a "near twin" of a real tool: it sounds related and it really works,
# but it does not answer the question the prompts ask. If the agent picks one, that is a
# tool-selection mistake we can count.
# ---------------------------------------------------------------------------------------------

def raw_column_info():                       # twin of describe_dataset
    return {"raw_columns": [{"column": c, "dtype": str(t)} for c, t in raw.dtypes.items()],
            "n_raw_columns": int(raw.shape[1])}


def count_patients_by(feature):              # twin of readmission_rate_by
    counts = patients[feature].value_counts().sort_index()
    if feature in NUMERIC and counts.size > 15:
        counts = pd.qcut(patients[feature], q=5, duplicates="drop").value_counts().sort_index()
        counts.index = counts.index.astype(str)
    return {"feature": feature, "counts": {str(k): int(v) for k, v in counts.items()}}


def get_model_settings(model_type):          # twin of evaluate_model
    params = models[model_type].get_params()
    keep = {k: v for k, v in params.items() if isinstance(v, (int, float, str, bool)) or v is None}
    return {"model": model_type, "settings": keep}


def list_feature_names(model_type):          # twin of get_feature_importance
    return {"model": model_type, "n_input_columns": int(X_train.shape[1]),
            "input_columns": list(X_train.columns)}


def list_low_risk_patients(n):               # twin of list_high_risk_patients
    cols = ["encounter_id", "risk_score", "age_years", "primary_diagnosis", "number_inpatient", "discharge_to", "readmit_30"]
    low = test_patients.nsmallest(n, "risk_score")[cols].round({"risk_score": 3})
    return {"patients": low.to_dict(orient="records")}


def get_patient_demographics(encounter_id):  # twin of get_patient_profile
    match = test_patients[test_patients["encounter_id"] == encounter_id]
    if match.empty:
        raise ValueError(f"encounter_id {encounter_id} not found in the test set")
    row = match.iloc[0]
    return {"encounter_id": int(encounter_id), "age_years": int(row["age_years"]),
            "gender": row["gender"], "race": row["race"]}


def plot_feature_distribution(feature):      # twin of plot_readmission_rate
    data = count_patients_by(feature)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(list(data["counts"].keys()), list(data["counts"].values()), color="#96c3eb")
    ax.set(title=f"Number of patients by {feature}", ylabel="Patients")
    plt.xticks(rotation=30, ha="right"); plt.tight_layout()
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    path = CHART_DIR / f"distribution_of_{feature}.png"
    fig.savefig(path); plt.close(fig)
    return {"chart_saved_to": str(path.relative_to(HERE)), **data}


REAL_TOOLS = ["describe_dataset", "readmission_rate_by", "evaluate_model", "get_feature_importance",
              "list_high_risk_patients", "get_patient_profile", "plot_readmission_rate"]
DECOY_TOOLS = ["raw_column_info", "count_patients_by", "get_model_settings", "list_feature_names",
               "list_low_risk_patients", "get_patient_demographics", "plot_feature_distribution"]
TWIN_OF = dict(zip(DECOY_TOOLS, REAL_TOOLS))

TOOL_FUNCTIONS = {name: globals()[name] for name in REAL_TOOLS + DECOY_TOOLS}


# ---------------------------------------------------------------------------------------------
# 2c. TOOL DEFINITIONS (what the LLM sees: name, description, input schema)
# ---------------------------------------------------------------------------------------------

FEATURE_ARG = {"type": "string", "enum": FEATURES}
MODEL_ARG = {"type": "string", "enum": MODEL_NAMES}

# arguments of every tool: {argument: (schema, (min, max) or None)}
TOOL_ARGS = {
    "describe_dataset":          {},
    "readmission_rate_by":       {"feature": (FEATURE_ARG, None)},
    "evaluate_model":            {"model_type": (MODEL_ARG, None)},
    "get_feature_importance":    {"model_type": (MODEL_ARG, None),
                                  "top_n": ({"type": "integer", "description": "between 3 and 20"}, (3, 20))},
    "list_high_risk_patients":   {"n": ({"type": "integer", "description": "between 1 and 20"}, (1, 20))},
    "get_patient_profile":       {"encounter_id": ({"type": "integer"}, None)},
    "plot_readmission_rate":     {"feature": (FEATURE_ARG, None)},
    "raw_column_info":           {},
    "count_patients_by":         {"feature": (FEATURE_ARG, None)},
    "get_model_settings":        {"model_type": (MODEL_ARG, None)},
    "list_feature_names":        {"model_type": (MODEL_ARG, None)},
    "list_low_risk_patients":    {"n": ({"type": "integer", "description": "between 1 and 20"}, (1, 20))},
    "get_patient_demographics":  {"encounter_id": ({"type": "integer"}, None)},
    "plot_feature_distribution": {"feature": (FEATURE_ARG, None)},
}

# "original" descriptions: the 7 real ones are word-for-word the notebook's
DESCRIPTIONS = {
    "describe_dataset": "Summary of the cleaned diabetic-patient dataset: size, cleaning steps, overall 30-day "
        "readmission rate, and the list of features with their possible values. Call this first.",
    "readmission_rate_by": "30-day readmission rate broken down by the groups of ONE feature (numeric features "
        "are split into quintiles). Use it to explore associations.",
    "evaluate_model": "Test-set performance (AUC, share of readmissions caught in the top-20% riskiest "
        "patients) of an already-trained model.",
    "get_feature_importance": "Most important features of a trained model. Logistic regression returns odds "
        "ratios (direction of effect); gradient boosting returns permutation importance (strength of effect).",
    "list_high_risk_patients": "The n patients in the held-out test set with the highest predicted 30-day "
        "readmission risk.",
    "get_patient_profile": "Full record of one test-set patient: predicted risk, percentile, and the specific "
        "factors raising or lowering their risk.",
    "plot_readmission_rate": "Create and display a bar chart of 30-day readmission rate by one feature. Also "
        "returns the underlying numbers.",
    "raw_column_info": "Names and data types of every column in the original raw CSV file, before any "
        "cleaning or feature engineering.",
    "count_patients_by": "Number of patients in each group of ONE feature (numeric features with many values "
        "are split into quintiles).",
    "get_model_settings": "Training settings (hyperparameters such as learning rate, regularization and "
        "number of iterations) of an already-trained model.",
    "list_feature_names": "Names of all input columns an already-trained model uses, after one-hot encoding "
        "of the categorical features.",
    "list_low_risk_patients": "The n patients in the held-out test set with the lowest predicted 30-day "
        "readmission risk.",
    "get_patient_demographics": "Basic demographics (age, gender and race) of one test-set patient.",
    "plot_feature_distribution": "Create and display a bar chart of how many patients fall into each group of "
        "one feature. Also returns the underlying counts.",
}

# Q3: longer versions of 4 target tools (2 real, 2 decoys)
#   "long"      ~1.5x the words: the original plus genuinely useful detail
#   "very_long" ~2.5x the words: the long version plus repetitive restating, no new information
LONG_DESCRIPTIONS = {
    "readmission_rate_by": {
        "long": DESCRIPTIONS["readmission_rate_by"] + " Shows each group's patient count and readmission rate, "
            "plus the overall rate.",
        "very_long": DESCRIPTIONS["readmission_rate_by"] + " Shows each group's patient count and readmission "
            "rate, plus the overall rate. In other words, it shows the readmission rate for each group of one "
            "feature, so you can compare groups and explore associations.",
    },
    "evaluate_model": {
        "long": DESCRIPTIONS["evaluate_model"] + " Also returns accuracy, precision, recall and F1 scores.",
        "very_long": DESCRIPTIONS["evaluate_model"] + " Also returns accuracy, precision, recall and F1 scores. "
            "In other words, it reports how well a trained model performs on the test set.",
    },
    "count_patients_by": {
        "long": DESCRIPTIONS["count_patients_by"] + " Each group is listed with its exact patient count.",
        "very_long": DESCRIPTIONS["count_patients_by"] + " Each group is listed with its exact patient count. "
            "In other words, it counts how many patients are in each group of the one chosen feature.",
    },
    "get_model_settings": {
        "long": DESCRIPTIONS["get_model_settings"] + " Shows the exact values used to train it.",
        "very_long": DESCRIPTIONS["get_model_settings"] + " Shows the exact values used to train it. In other "
            "words, it lists exactly how the model was configured before it was trained on data.",
    },
}
Q3_TARGETS = list(LONG_DESCRIPTIONS)
LENGTH_LEVELS = ["original", "long", "very_long"]


def word_count(text):
    return len(text.split())


def description_for(name, length="original"):
    if length == "original":
        return DESCRIPTIONS[name]
    return LONG_DESCRIPTIONS[name][length]


def ollama_tool(name, description):
    """One tool in the format Ollama expects (same JSON Schema idea as the notebook)."""
    props = {arg: schema for arg, (schema, _) in TOOL_ARGS[name].items()}
    return {"type": "function",
            "function": {"name": name, "description": description,
                         "parameters": {"type": "object", "properties": props, "required": list(props)}}}


def build_tools(names, lengths=None):
    """The tool list (the 'menu') in exactly the given order. lengths = {tool_name: 'long' | 'very_long'}."""
    lengths = lengths or {}
    return [ollama_tool(n, description_for(n, lengths.get(n, "original"))) for n in names]


# ---------------------------------------------------------------------------------------------
# 3. RUNNING A TOOL (checks the arguments first, so a small LLM's mistakes don't crash anything)
# ---------------------------------------------------------------------------------------------

def execute_tool(name, args):
    """Returns (result_text, is_error). Errors go back to the agent so it can try again."""
    if name not in TOOL_FUNCTIONS:
        return f"Error: there is no tool named '{name}'.", True
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            return f"Error: arguments were not valid JSON: {args[:200]}", True
    args = dict(args or {})

    clean = {}
    for arg, (schema, limits) in TOOL_ARGS[name].items():
        if arg not in args:
            return f"Error: missing required argument '{arg}'.", True
        value = args[arg]
        if schema["type"] == "integer":
            try:
                value = int(float(value))
            except (TypeError, ValueError):
                return f"Error: '{arg}' must be an integer, got {value!r}.", True
            if limits:
                value = min(max(value, limits[0]), limits[1])
        elif "enum" in schema and value not in schema["enum"]:
            return f"Error: '{arg}' must be one of {schema['enum']}, got {value!r}.", True
        clean[arg] = value

    try:
        return json.dumps(TOOL_FUNCTIONS[name](**clean), default=str), False
    except Exception as e:
        return f"Error: {e}", True


# ---------------------------------------------------------------------------------------------
# 4. THE AGENT LOOP (ReAct) WITH OLLAMA
# ---------------------------------------------------------------------------------------------

SYSTEM_PROMPT = '''You are a clinical data-analyst agent supporting a hospital quality-improvement team
that wants to reduce 30-day readmissions among diabetic patients (a Medicare HRRP penalty measure).

You have tools that query a cleaned dataset of ~70,000 diabetic inpatients from 130 US hospitals (1999-2008)
and two already-trained models. Work like a careful analyst:
- Ground every number you report in a tool result. Never invent statistics.
- Use several tools when needed: explore the data, check model evidence, and cross-check findings.
- Remember that associations are not causation, and note important caveats.
- Your final answer is read by clinicians and administrators: clear plain language, under ~300 words,
  use short headings/bullets, and end with concrete, practical recommendations.
- You are decision SUPPORT; final clinical decisions belong to the care team.'''


class OllamaUnavailable(Exception):
    """Ollama could not be reached even after retrying. The run is NOT counted, so it is redone later."""


def check_ollama(host, model):
    """Fails early with a clear message if Ollama isn't running or the model isn't downloaded."""
    try:
        tags = requests.get(f"{host}/api/tags", timeout=10).json()
    except requests.RequestException:
        raise SystemExit(f"Can't reach Ollama at {host}. Open the Ollama app (or run `ollama serve`) and try again.")
    names = [m["name"] for m in tags.get("models", [])]
    if model not in names and f"{model}:latest" not in names:
        raise SystemExit(f"Model '{model}' isn't downloaded. Run:  ollama pull {model}\n"
                         f"Models you have: {names or 'none'}")


def call_ollama(host, model, messages, tools, temperature, seed, num_ctx, timeout=300,
                retry_waits=(10, 60)):   # wait up to 5 min per try, retry twice
    payload = {"model": model, "messages": messages, "tools": tools, "stream": False,
               "keep_alive": "60m",
               "options": {"temperature": temperature, "seed": seed, "num_ctx": num_ctx,
                          "num_predict": 1500}} # max length of 1 reply
    last_error = None
    for wait in (0,) + tuple(retry_waits):
        if wait:
            print(f"    Ollama problem ({last_error}); retrying in {wait}s ...", flush=True)
            time.sleep(wait)
        try:
            r = requests.post(f"{host}/api/chat", json=payload, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            last_error = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code == 400:       # bad request won't fix itself by retrying
                raise RuntimeError(last_error)
        except requests.RequestException as e:
            last_error = type(e).__name__
    raise OllamaUnavailable(last_error)


def run_agent(question, tools, model="qwen2.5:7b", host="http://localhost:11434",
              temperature=0.8, seed=None, num_ctx=16384, max_steps=12, verbose=True):
    """Runs the agent once and returns a record of everything it did (for the experiment log)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]          # <- MEMORY
    calls, thoughts = [], []
    prompt_tokens = output_tokens = 0
    start = time.time()
    answer, stop = None, "max_steps"

    for step in range(1, max_steps + 1):                         # <- GUARDRAIL
        resp = call_ollama(host, model, messages, tools, temperature, seed, num_ctx)   # <- MODEL
        msg = resp.get("message", {})
        prompt_tokens += resp.get("prompt_eval_count", 0) or 0
        output_tokens += resp.get("eval_count", 0) or 0
        tool_calls = msg.get("tool_calls") or []
        text = (msg.get("content") or "").strip()

        messages.append({"role": "assistant", "content": msg.get("content") or "",
                         **({"tool_calls": tool_calls} if tool_calls else {})})
        if verbose:
            print(f"\n--- Step {step} ---")
            if text and tool_calls:
                print(f"[THINK]  {text[:600]}")

        if not tool_calls:                                       # no tool requested = final answer
            answer, stop = text, "answer"
            break
        if text:
            thoughts.append(text)

        for tc in tool_calls:                                    # <- TOOLS
            fn = tc.get("function", {})
            name, args = fn.get("name", ""), fn.get("arguments", {})
            result, is_error = execute_tool(name, args)
            calls.append({"step": step, "name": name, "args": args, "is_error": is_error,
                          "result_chars": len(result)})
            if verbose:
                print(f"[ACT]    {name}({json.dumps(args, default=str)})")
                print(f"[OBSERVE] {result[:250]}{'...' if len(result) > 250 else ''}")
            messages.append({"role": "tool", "content": result, "tool_name": name})

    if verbose:
        print(f"\n{'=' * 100}\nFINISHED ({stop}) in {step} steps, {len(calls)} tool calls, "
              f"{time.time() - start:.0f}s\n{'=' * 100}\n")

    return {"final_answer": answer, "stop_reason": stop, "steps": step, "tool_calls": calls,
            "n_tool_calls": len(calls), "thoughts": thoughts, "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens, "seconds": round(time.time() - start, 1),
            "messages": messages}


def encounter_ids_in(text):
    """Encounter IDs (from the test set) mentioned in the agent's answer, in order of first mention."""
    seen = []
    for m in re.findall(r"\d{5,}", (text or "").replace(",", "")):
        i = int(m)
        if i in TEST_IDS and i not in seen:
            seen.append(i)
    return seen
