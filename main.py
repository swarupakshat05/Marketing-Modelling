
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier, XGBRegressor


FILE_PATH = "/content/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"

df = pd.read_csv(FILE_PATH)

print("=" * 70)
print("DATASET")
print("=" * 70)
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())


df = df.copy()

# Treatment indicator
# 1 = received an email
# 0 = no email
df["treatment"] = (df["segment"] != "No E-Mail").astype(int)

# Email type
df["email_type"] = np.where(
    df["segment"] == "Womens E-Mail",
    1,
    np.where(
        df["segment"] == "Mens E-Mail",
        0,
        np.nan
    )
)

TARGET = "conversion"



summary = df.groupby("treatment").agg(
    customers=("conversion", "size"),
    conversion_rate=("conversion", "mean"),
    average_spend=("spend", "mean")
)

summary["conversion_rate"] *= 100

print("\n" + "=" * 70)
print("CAMPAIGN PERFORMANCE")
print("=" * 70)
print(summary)

control_rate = df.loc[
    df["treatment"] == 0,
    "conversion"
].mean()

treatment_rate = df.loc[
    df["treatment"] == 1,
    "conversion"
].mean()

ate = treatment_rate - control_rate

relative_lift = (
    ate / control_rate
    if control_rate > 0
    else np.nan
)

print(f"\nControl conversion rate   : {control_rate:.4%}")
print(f"Treatment conversion rate : {treatment_rate:.4%}")
print(f"Average Treatment Effect  : {ate:.4%}")
print(f"Relative conversion lift  : {relative_lift:.2%}")


n_boot = 2000

boot_ates = []

rng = np.random.default_rng(42)

conv = df["conversion"].values
treat = df["treatment"].values

n = len(df)

for _ in range(n_boot):

    idx = rng.integers(
        0,
        n,
        n
    )

    t_b = treat[idx]
    c_b = conv[idx]

    if (
        t_b.sum() == 0
        or
        (t_b == 0).sum() == 0
    ):
        continue

    boot_ate = (
        c_b[t_b == 1].mean()
        -
        c_b[t_b == 0].mean()
    )

    boot_ates.append(boot_ate)


ate_ci_low, ate_ci_high = np.percentile(
    boot_ates,
    [2.5, 97.5]
)

print(
    f"95% CI for ATE: "
    f"{ate_ci_low:.4%} to {ate_ci_high:.4%}"
)



feature_cols = [
    "recency",
    "history_segment",
    "history",
    "mens",
    "womens",
    "zip_code",
    "newbie",
    "channel",
    "visit"
]

X = df[feature_cols].copy()

y = df["conversion"].copy()

treatment = df["treatment"].copy()



categorical_features = [
    "history_segment",
    "zip_code",
    "channel"
]

numeric_features = [
    "recency",
    "history",
    "mens",
    "womens",
    "newbie",
    "visit"
]



preprocessor = ColumnTransformer(

    transformers=[

        (
            "num",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                ),
                (
                    "scaler",
                    StandardScaler()
                )
            ]),
            numeric_features
        ),

        (
            "cat",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent"
                    )
                ),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    )
                )
            ]),
            categorical_features
        )
    ]
)



indices = np.arange(len(df))

stratification_key = (
    df["treatment"].astype(str)
    + "_"
    + df["conversion"].astype(str)
)

train_idx, test_idx = train_test_split(

    indices,

    test_size=0.30,

    random_state=42,

    stratify=stratification_key
)


X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

t_train = treatment.iloc[train_idx]
t_test = treatment.iloc[test_idx]


print("\n" + "=" * 70)
print("TRAIN / TEST SPLIT")
print("=" * 70)

print("Train size:", len(train_idx))
print("Test size :", len(test_idx))



def create_xgb_classifier():

    return Pipeline([

        (
            "preprocessor",
            preprocessor
        ),

        (
            "model",

            XGBClassifier(

                n_estimators=300,

                max_depth=4,

                learning_rate=0.04,

                subsample=0.8,

                colsample_bytree=0.8,

                objective="binary:logistic",

                eval_metric="logloss",

                random_state=42
            )
        )
    ])



response_model = create_xgb_classifier()

response_model.fit(
    X_train,
    y_train
)

response_pred = response_model.predict_proba(
    X_test
)[:, 1]

response_auc = roc_auc_score(
    y_test,
    response_pred
)

print("\n" + "=" * 70)
print("RESPONSE MODEL")
print("=" * 70)

print(
    f"ROC-AUC: {response_auc:.4f}"
)



X_treated_train = X_train[
    t_train.values == 1
]

y_treated_train = y_train[
    t_train.values == 1
]

X_control_train = X_train[
    t_train.values == 0
]

y_control_train = y_train[
    t_train.values == 0
]


treated_model = create_xgb_classifier()

control_model = create_xgb_classifier()


treated_model.fit(
    X_treated_train,
    y_treated_train
)

control_model.fit(
    X_control_train,
    y_control_train
)


# Predicted probability under treatment
p_treated = treated_model.predict_proba(
    X_test
)[:, 1]


# Predicted probability under control
p_control = control_model.predict_proba(
    X_test
)[:, 1]


# Individual Treatment Effect
t_learner_uplift = (
    p_treated
    -
    p_control
)


# Fit preprocessing ONLY on training data
X_all_train_encoded = preprocessor.fit_transform(
    X_train
)

X_test_encoded = preprocessor.transform(
    X_test
)


X_treat_encoded = (
    X_all_train_encoded[
        t_train.values == 1
    ]
)

X_control_encoded = (
    X_all_train_encoded[
        t_train.values == 0
    ]
)


y_treat = y_train[
    t_train.values == 1
].values

y_control = y_train[
    t_train.values == 0
].values



mu1_model = XGBRegressor(

    n_estimators=300,

    max_depth=4,

    learning_rate=0.04,

    subsample=0.8,

    colsample_bytree=0.8,

    objective="reg:squarederror",

    random_state=42
)


mu0_model = XGBRegressor(

    n_estimators=300,

    max_depth=4,

    learning_rate=0.04,

    subsample=0.8,

    colsample_bytree=0.8,

    objective="reg:squarederror",

    random_state=42
)


mu1_model.fit(
    X_treat_encoded,
    y_treat
)

mu0_model.fit(
    X_control_encoded,
    y_control
)


# Predictions for training population

mu1_train = mu1_model.predict(
    X_all_train_encoded
)

mu0_train = mu0_model.predict(
    X_all_train_encoded
)



D1 = (
    y_train.values
    -
    mu0_train
)

D0 = (
    mu1_train
    -
    y_train.values
)



tau1_model = XGBRegressor(

    n_estimators=300,

    max_depth=4,

    learning_rate=0.04,

    subsample=0.8,

    colsample_bytree=0.8,

    objective="reg:squarederror",

    random_state=42
)


tau0_model = XGBRegressor(

    n_estimators=300,

    max_depth=4,

    learning_rate=0.04,

    subsample=0.8,

    colsample_bytree=0.8,

    objective="reg:squarederror",

    random_state=42
)


tau1_model.fit(

    X_all_train_encoded[
        t_train.values == 1
    ],

    D1[
        t_train.values == 1
    ]
)


tau0_model.fit(

    X_all_train_encoded[
        t_train.values == 0
    ],

    D0[
        t_train.values == 0
    ]
)


tau1_test = tau1_model.predict(
    X_test_encoded
)

tau0_test = tau0_model.predict(
    X_test_encoded
)



propensity_model = LogisticRegression(
    max_iter=1000
)

propensity_model.fit(
    X_all_train_encoded,
    t_train.values
)


e_x_test = propensity_model.predict_proba(
    X_test_encoded
)[:, 1]


e_x_test = np.clip(
    e_x_test,
    0.01,
    0.99
)



x_learner_uplift = (

    e_x_test * tau0_test

    +

    (1 - e_x_test) * tau1_test
)


results = df.iloc[
    test_idx
].copy()


results["response_score"] = response_pred

results["t_learner_uplift"] = (
    t_learner_uplift
)

results["x_learner_uplift"] = (
    x_learner_uplift
)

results["predicted_treatment_response"] = (
    p_treated
)

results["predicted_control_response"] = (
    p_control
)

results["propensity_score"] = (
    e_x_test
)



uplift_threshold = (
    results["t_learner_uplift"].median()
)

control_response_median = (
    results["predicted_control_response"].median()
)


def classify_customer(row):

    uplift = row[
        "t_learner_uplift"
    ]

    treated = row[
        "predicted_treatment_response"
    ]

    control = row[
        "predicted_control_response"
    ]


    if uplift < 0:

        return "Do-Not-Disturb"


    if (
        uplift >= uplift_threshold
        and
        treated >= control
    ):

        return "Persuadable"


    if control >= control_response_median:

        return "Sure Thing"


    return "Lost Cause"


results["segment_uplift"] = (
    results.apply(
        classify_customer,
        axis=1
    )
)


print("\n" + "=" * 70)
print("CUSTOMER SEGMENTS")
print("=" * 70)

print(
    results["segment_uplift"].value_counts()
)



def calculate_uplift_curve(
    data,
    score_col
):

    d = data.copy()

    d = d.sort_values(
        score_col,
        ascending=False
    ).reset_index(
        drop=True
    )


    p = d["treatment"].mean()


    d["weighted_outcome"] = (

        d["conversion"]
        *
        (
            d["treatment"] / p
            -
            (
                1 - d["treatment"]
            )
            /
            (
                1 - p
            )
        )
    )


    d["cumulative_incremental"] = (
        d["weighted_outcome"].cumsum()
    )


    d["population_fraction"] = (
        np.arange(1, len(d) + 1)
        /
        len(d)
    )


    return d


# Calculate curves

qini_t = calculate_uplift_curve(
    results,
    "t_learner_uplift"
)

qini_x = calculate_uplift_curve(
    results,
    "x_learner_uplift"
)



def bootstrap_qini_ci(
    data,
    score_col,
    n_boot=200,
    n_points=20
):

    fractions = np.linspace(
        0.01,
        1.0,
        n_points
    )

    boot_curves = np.zeros(
        (
            n_boot,
            n_points
        )
    )

    n = len(data)

    rng = np.random.default_rng(
        123
    )


    for b in range(n_boot):

        idx = rng.integers(
            0,
            n,
            n
        )

        sample = data.iloc[idx]

        curve = calculate_uplift_curve(
            sample,
            score_col
        )


        for i, frac in enumerate(
            fractions
        ):

            k = max(
                1,
                int(
                    frac
                    *
                    len(curve)
                )
            )

            boot_curves[
                b,
                i
            ] = curve[
                "cumulative_incremental"
            ].iloc[
                k - 1
            ]


    lower = np.percentile(
        boot_curves,
        2.5,
        axis=0
    )

    upper = np.percentile(
        boot_curves,
        97.5,
        axis=0
    )


    return (
        fractions,
        lower,
        upper
    )


t_frac, t_low, t_high = (
    bootstrap_qini_ci(
        results,
        "t_learner_uplift"
    )
)


x_frac, x_low, x_high = (
    bootstrap_qini_ci(
        results,
        "x_learner_uplift"
    )
)

plt.figure(
    figsize=(10, 6)
)


plt.plot(
    qini_t["population_fraction"],
    qini_t["cumulative_incremental"],
    label="T-Learner"
)


plt.fill_between(
    t_frac,
    t_low,
    t_high,
    alpha=0.15
)


plt.plot(
    qini_x["population_fraction"],
    qini_x["cumulative_incremental"],
    label="X-Learner"
)


plt.fill_between(
    x_frac,
    x_low,
    x_high,
    alpha=0.15
)


# Random targeting benchmark

random_x = np.linspace(
    0,
    1,
    len(qini_t)
)

random_y = np.linspace(
    0,
    qini_t[
        "cumulative_incremental"
    ].iloc[-1],
    len(qini_t)
)


plt.plot(
    random_x,
    random_y,
    "--",
    label="Random Targeting"
)


plt.xlabel(
    "Fraction of Customers Targeted"
)

plt.ylabel(
    "Cumulative Incremental Conversions"
)

plt.title(
    "Qini / Incremental Gain Curve"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.show()



def calculate_auuc(curve):

    return np.trapz(
        curve["cumulative_incremental"],
        curve["population_fraction"]
    )


auuc_t = calculate_auuc(
    qini_t
)

auuc_x = calculate_auuc(
    qini_x
)


print("\n" + "=" * 70)
print("UPLIFT MODEL PERFORMANCE")
print("=" * 70)

print(
    f"T-Learner AUUC : {auuc_t:,.2f}"
)

print(
    f"X-Learner AUUC : {auuc_x:,.2f}"
)


CAMPAIGN_COST = 1.00

CONTRIBUTION_PER_CONVERSION = 50.00


# Expected incremental revenue

results[
    "expected_incremental_revenue"
] = (

    results[
        "t_learner_uplift"
    ]

    *

    CONTRIBUTION_PER_CONVERSION
)


# Expected incremental profit

results[
    "expected_incremental_profit"
] = (

    results[
        "expected_incremental_revenue"
    ]

    -

    CAMPAIGN_COST
)

TOP_FRACTION = 0.20

n_target = int(
    len(results)
    *
    TOP_FRACTION
)


top20_t = (

    results

    .sort_values(
        "t_learner_uplift",
        ascending=False
    )

    .head(n_target)

    .copy()
)


top20_x = (

    results

    .sort_values(
        "x_learner_uplift",
        ascending=False
    )

    .head(n_target)

    .copy()
)


top20_response = (

    results

    .sort_values(
        "response_score",
        ascending=False
    )

    .head(n_target)

    .copy()
)


# Random targeting benchmark

top20_random = results.sample(
    n=n_target,
    random_state=42
).copy()



def evaluate_targeting(
    targeted
):

    treated = targeted[
        targeted["treatment"] == 1
    ]

    control = targeted[
        targeted["treatment"] == 0
    ]


    treated_rate = (

        treated["conversion"].mean()

        if len(treated) > 0

        else np.nan
    )


    control_rate = (

        control["conversion"].mean()

        if len(control) > 0

        else np.nan
    )


    incremental_rate = (
        treated_rate
        -
        control_rate
    )


    return {

        "customers": len(targeted),

        "treated_customers": len(treated),

        "control_customers": len(control),

        "treated_conversion":
            treated_rate,

        "control_conversion":
            control_rate,

        "incremental_conversion":
            incremental_rate
    }


top20_metrics = evaluate_targeting(
    top20_t
)


random_metrics = evaluate_targeting(
    top20_random
)


response_metrics = evaluate_targeting(
    top20_response
)


x_learner_metrics = evaluate_targeting(
    top20_x
)


print("\n" + "=" * 70)
print("TOP 20% TARGETING")
print("=" * 70)

for key, value in top20_metrics.items():

    if "conversion" in key:

        print(
            f"{key}: {value:.4%}"
        )

    else:

        print(
            f"{key}: {value:,}"
        )



comparison = pd.DataFrame({

    "Strategy": [

        "Random",

        "Response Model",

        "T-Learner",

        "X-Learner"
    ],


    "Incremental Conversion": [

        random_metrics[
            "incremental_conversion"
        ],

        response_metrics[
            "incremental_conversion"
        ],

        top20_metrics[
            "incremental_conversion"
        ],

        x_learner_metrics[
            "incremental_conversion"
        ]
    ]
})


print("\n" + "=" * 70)
print("RESPONSE MODEL VS UPLIFT MODELS")
print("=" * 70)

print(
    comparison
)



profitable_customers = (

    results[
        results[
            "expected_incremental_profit"
        ] > 0
    ]

    .copy()

    .sort_values(
        "expected_incremental_profit",
        ascending=False
    )
)


print("\n" + "=" * 70)
print("PROFITABLE CUSTOMERS")
print("=" * 70)

print(
    "Positive expected-profit customers:",
    len(profitable_customers)
)


print(
    "Percentage of test population:",
    f"{len(profitable_customers) / len(results):.2%}"
)



sensitivity_rows = []


for contribution in [
    20,
    35,
    50,
    65,
    80,
    100
]:

    profit = (

        results[
            "t_learner_uplift"
        ]

        *
        contribution

        -
        CAMPAIGN_COST
    )


    positive_profit = (
        profit[profit > 0]
    )


    sensitivity_rows.append({

        "contribution_per_conversion":
            contribution,

        "n_profitable_customers":
            len(positive_profit),

        "total_expected_profit":
            positive_profit.sum()
    })


sensitivity_df = pd.DataFrame(
    sensitivity_rows
)


print("\n" + "=" * 70)
print("PROFIT SENSITIVITY")
print("=" * 70)

print(
    sensitivity_df
)



BUDGET = 10000.00

MAX_CUSTOMERS = int(
    BUDGET
    /
    CAMPAIGN_COST
)


# Rank by expected incremental profit

optimal_target = (

    results

    .sort_values(
        "expected_incremental_profit",
        ascending=False
    )

    .head(MAX_CUSTOMERS)

    .copy()
)


# Never target customers with negative expected profit

optimal_target = optimal_target[
    optimal_target[
        "expected_incremental_profit"
    ] > 0
]


total_expected_profit = (
    optimal_target[
        "expected_incremental_profit"
    ].sum()
)


total_expected_incremental_revenue = (
    optimal_target[
        "expected_incremental_revenue"
    ].sum()
)


total_campaign_cost = (
    len(optimal_target)
    *
    CAMPAIGN_COST
)


expected_roi = (

    total_expected_profit
    /
    total_campaign_cost

    if total_campaign_cost > 0

    else np.nan
)


print("\n" + "=" * 70)
print("CAMPAIGN OPTIMIZATION")
print("=" * 70)

print(
    f"Budget                       : ${BUDGET:,.2f}"
)

print(
    f"Customers targeted           : {len(optimal_target):,}"
)

print(
    f"Campaign cost                : ${total_campaign_cost:,.2f}"
)

print(
    f"Expected incremental revenue : "
    f"${total_expected_incremental_revenue:,.2f}"
)

print(
    f"Expected incremental profit  : "
    f"${total_expected_profit:,.2f}"
)

print(
    f"Expected ROI                 : "
    f"{expected_roi:.2%}"
)



sorted_profit = (

    results

    .sort_values(
        "expected_incremental_profit",
        ascending=False
    )

    .reset_index(
        drop=True
    )
)


sorted_profit[
    "cumulative_profit"
] = (

    sorted_profit[
        "expected_incremental_profit"
    ]

    .clip(
        lower=0
    )

    .cumsum()
)


sorted_profit[
    "customers_targeted"
] = np.arange(
    1,
    len(sorted_profit) + 1
)


plt.figure(
    figsize=(10, 6)
)


plt.plot(
    sorted_profit[
        "customers_targeted"
    ],

    sorted_profit[
        "cumulative_profit"
    ]
)


plt.axhline(
    0,
    linestyle="--"
)


plt.xlabel(
    "Customers Targeted"
)

plt.ylabel(
    "Cumulative Expected Incremental Profit"
)

plt.title(
    "Campaign Profit Optimization Curve"
)

plt.grid(
    alpha=0.3
)

plt.tight_layout()

plt.show()



segment_summary = (

    results

    .groupby(
        "segment_uplift"
    )

    .agg(

        customers=(
            "conversion",
            "size"
        ),

        avg_uplift=(
            "t_learner_uplift",
            "mean"
        ),

        avg_purchase_with_campaign=(
            "predicted_treatment_response",
            "mean"
        ),

        avg_purchase_without_campaign=(
            "predicted_control_response",
            "mean"
        ),

        expected_profit=(
            "expected_incremental_profit",
            "mean"
        )
    )

    .sort_values(
        "avg_uplift",
        ascending=False
    )
)


print("\n" + "=" * 70)
print("BUSINESS SEGMENTATION")
print("=" * 70)

print(
    segment_summary
)



output_columns = [

    "recency",

    "history",

    "mens",

    "womens",

    "zip_code",

    "newbie",

    "channel",

    "treatment",

    "conversion",

    "response_score",

    "predicted_treatment_response",

    "predicted_control_response",

    "propensity_score",

    "t_learner_uplift",

    "x_learner_uplift",

    "segment_uplift",

    "expected_incremental_revenue",

    "expected_incremental_profit"
]



results[
    output_columns
].sort_values(
    "expected_incremental_profit",
    ascending=False
).to_csv(
    "uplift_customer_scores.csv",
    index=False
)


top20_t[
    output_columns
].sort_values(
    "t_learner_uplift",
    ascending=False
).to_csv(
    "top20_uplift_customers.csv",
    index=False
)


optimal_target[
    output_columns
].to_csv(
    "optimal_campaign_target.csv",
    index=False
)



segment_summary.to_csv(
    "uplift_segment_summary.csv"
)



comparison.to_csv(
    "model_comparison.csv",
    index=False
)


sensitivity_df.to_csv(
    "profit_sensitivity_analysis.csv",
    index=False
)


print("\n" + "=" * 70)
print("FILES CREATED")
print("=" * 70)

print(
    "uplift_customer_scores.csv"
)

print(
    "top20_uplift_customers.csv"
)

print(
    "optimal_campaign_target.csv"
)

print(
    "uplift_segment_summary.csv"
)

print(
    "model_comparison.csv"
)

print(
    "profit_sensitivity_analysis.csv"
)



print("\n")

print("=" * 70)

print(
    "FINAL PROJECT SUMMARY"
)

print("=" * 70)


print(
    f"""
Dataset:
    {len(df):,} customers

Overall treatment effect:
    {ate:.4%}
    95% CI: {ate_ci_low:.4%} to {ate_ci_high:.4%}

Relative campaign lift:
    {relative_lift:.2%}

Response model ROC-AUC:
    {response_auc:.4f}

T-Learner AUUC:
    {auuc_t:,.2f}

X-Learner AUUC:
    {auuc_x:,.2f}

Top 20% T-Learner incremental conversion:
    {top20_metrics["incremental_conversion"]:.4%}

Profitable customers:
    {len(profitable_customers):,}

Optimally targeted customers:
    {len(optimal_target):,}

Expected incremental revenue:
    ${total_expected_incremental_revenue:,.2f}

Expected incremental profit:
    ${total_expected_profit:,.2f}

Expected campaign ROI:
    {expected_roi:.2%}
"""
)



print("=" * 70)
print("RECOMMENDATION")
print("=" * 70)

if auuc_t > auuc_x:

    print(
        "T-Learner provides the stronger uplift ranking "
        "based on AUUC."
    )

else:

    print(
        "X-Learner provides the stronger uplift ranking "
        "based on AUUC."
    )


print(
    f"\nRecommended targeting size: "
    f"{len(optimal_target):,} customers"
)

print(
    "Target customers with positive expected "
    "incremental profit rather than using blanket targeting."
)

print("=" * 70)
