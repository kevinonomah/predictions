"""Check that the app encodes applicants the same way the notebook trained RF.sav.

Run with:  python -m pytest test_features.py   (or: python test_features.py)
"""

import pickle

import pandas as pd

from features import FEATURE_ORDER, encode_applicant


def notebook_encoding(data):
    """The preprocessing from loan_prediction.ipynb, condensed."""
    data = data.copy()
    for col in ["Gender", "Married", "Dependents", "Self_Employed", "Credit_History"]:
        data[col] = data[col].fillna(data[col].mode()[0])
    data["LoanAmount"] = data["LoanAmount"].fillna(data["LoanAmount"].median())
    data["Loan_Amount_Term"] = data["Loan_Amount_Term"].fillna(data["Loan_Amount_Term"].median())
    dummies = pd.concat([
        pd.get_dummies(data["Gender"]),
        pd.get_dummies(data["Married"]).rename(columns={"Yes": "Married_yes", "No": "NotMarried"}),
        pd.get_dummies(data["Dependents"]).rename(columns={"0": "Dependents_0", "1": "Dependents_1",
                                                           "2": "Dependents_2", "3+": "Dependents_3+"}),
        pd.get_dummies(data["Education"]),
        pd.get_dummies(data["Self_Employed"]).rename(columns={"Yes": "Self_Employed_yes", "No": "NotSelf_Employed"}),
        pd.get_dummies(data["Property_Area"]),
    ], axis=1).astype(int)
    return data, pd.concat([data, dummies], axis=1)[FEATURE_ORDER]


def app_encoding(filled):
    rows = [encode_applicant(r.Gender, r.Married, r.Dependents, r.Education, r.Self_Employed,
                             r.ApplicantIncome, r.CoapplicantIncome, r.LoanAmount,
                             r.Loan_Amount_Term, r.Credit_History, r.Property_Area)
            for r in filled.itertuples()]
    return pd.concat(rows, ignore_index=True)


def test_columns_match_model():
    model = pickle.load(open("RF.sav", "rb"))
    assert list(model.feature_names_in_) == FEATURE_ORDER


def test_app_matches_notebook_on_training_data():
    filled, expected = notebook_encoding(pd.read_csv("train.csv"))
    got = app_encoding(filled)
    pd.testing.assert_frame_equal(got.astype(float), expected.reset_index(drop=True).astype(float))

    model = pickle.load(open("RF.sav", "rb"))
    assert (model.predict(got) == model.predict(expected)).all()


if __name__ == "__main__":
    test_columns_match_model()
    test_app_matches_notebook_on_training_data()
    print("All checks passed.")
