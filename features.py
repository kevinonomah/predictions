"""Turn one loan application into the feature row RF.sav was trained on.

The notebook one-hot encodes the categorical columns with pd.get_dummies and
keeps one column per binary category (Male, Married_yes, Graduate,
Self_Employed_yes), all four Dependents columns and all three Property_Area
columns. Every one-hot column is 0 or 1, and the columns must be in exactly
this order.
"""

import pandas as pd

FEATURE_ORDER = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Male",
    "Married_yes",
    "Dependents_0",
    "Dependents_1",
    "Dependents_2",
    "Dependents_3+",
    "Graduate",
    "Self_Employed_yes",
    "Rural",
    "Semiurban",
    "Urban",
]


def encode_applicant(gender, married, dependents, education, self_employed,
                     applicant_income, coapplicant_income, loan_amount,
                     loan_amount_term, credit_history, property_area):
    """Return a one-row DataFrame with the model's column names and order.

    Categorical inputs use the dataset's own labels: gender "Male"/"Female",
    married and self_employed "Yes"/"No", dependents "0"/"1"/"2"/"3+",
    education "Graduate"/"Not Graduate", property_area
    "Rural"/"Semiurban"/"Urban".
    """
    row = {
        "ApplicantIncome": float(applicant_income),
        "CoapplicantIncome": float(coapplicant_income),
        "LoanAmount": float(loan_amount),
        "Loan_Amount_Term": float(loan_amount_term),
        "Credit_History": float(credit_history),
        "Male": int(gender == "Male"),
        "Married_yes": int(married == "Yes"),
        "Dependents_0": int(dependents == "0"),
        "Dependents_1": int(dependents == "1"),
        "Dependents_2": int(dependents == "2"),
        "Dependents_3+": int(dependents == "3+"),
        "Graduate": int(education == "Graduate"),
        "Self_Employed_yes": int(self_employed == "Yes"),
        "Rural": int(property_area == "Rural"),
        "Semiurban": int(property_area == "Semiurban"),
        "Urban": int(property_area == "Urban"),
    }
    return pd.DataFrame([row], columns=FEATURE_ORDER)
