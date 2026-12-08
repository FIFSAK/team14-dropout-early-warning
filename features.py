"""Feature engineering shared by the notebook and the Streamlit app.

The saved pipeline refers to these functions by module name, so the
app must import this file: joblib cannot find functions that were
defined inside a notebook.
"""
import numpy as np
from sklearn.feature_selection import mutual_info_classif

NOMINAL = ['Marital status', 'Application mode', 'Course',
           'Previous qualification', 'Nacionality',
           "Mother's qualification", "Father's qualification",
           "Mother's occupation", "Father's occupation"]
FINANCE = ['Debtor', 'Tuition fees up to date']
CONCENTRATED = ['Nacionality', 'Educational special needs',
                'International']
MACRO = ['Unemployment rate', 'Inflation rate', 'GDP']
BINARY = ['Daytime/evening attendance', 'Displaced',
          'Educational special needs', 'Debtor',
          'Tuition fees up to date', 'Gender', 'Scholarship holder',
          'International']


def engineer(frame, stage=1, options=()):
    """Keep the fields known at `stage` and apply the chosen options.

    stage: 0 = enrolment, 1 = after semester 1, 2 = after semester 2.
    Absent columns are skipped, so the app may omit fields that the
    pipeline drops anyway (financial flags, later semesters).
    """
    out = frame.copy()
    if 'finance' not in options:
        out = out.drop(columns=FINANCE, errors='ignore')
    if 'concentrated' in options:
        out = out.drop(columns=CONCENTRATED, errors='ignore')
    if 'macro' in options:
        out = out.drop(columns=MACRO, errors='ignore')
    for number, tag in enumerate(['1st sem', '2nd sem'], start=1):
        prefix = 'Curricular units ' + tag + ' '
        if number > stage:
            out = out.drop(columns=[c for c in out
                                    if c.startswith(prefix)])
            continue
        enrolled = out[prefix + '(enrolled)'].replace(0, np.nan)
        approved = out[prefix + '(approved)']
        rates = {'approval': approved,
                 'intensity': out[prefix + '(evaluations)']}
        for option, numerator in rates.items():
            if option in options:
                out[f'{option}_{number}'] = numerator / enrolled
                if number == 2:
                    out[f'{option}_change'] = (out[f'{option}_2']
                                               - out[f'{option}_1'])
        if 'flag' in options:
            passed_none = (approved == 0).where(approved.notna())
            out[f'zero_pass_{number}'] = passed_none.astype(float)
    if 'log' in options:
        out['Age at enrollment'] = np.log1p(out['Age at enrollment'])
    for column in NOMINAL:
        if column in out:
            out[column] = out[column].astype(object)
    return out


def binary_columns(frame):
    """0/1 flags: imputed but not scaled."""
    return [c for c in frame.columns
            if c in BINARY or c.startswith('zero_pass')]


def nominal_columns(frame):
    """Integer-coded categories: one-hot encoded."""
    return [c for c in frame.columns if c in NOMINAL]


def numeric_columns(frame):
    """Grades, counts, rates and other measurements: scaled."""
    skip = set(binary_columns(frame)) | set(NOMINAL)
    return [c for c in frame.columns if c not in skip]


def mutual_information(array, target):
    """Mutual information; columns with <=25 values count as discrete."""
    discrete = np.array([np.unique(c).size <= 25 for c in array.T])
    encoded = array.copy()
    for column in np.flatnonzero(discrete):
        encoded[:, column] = np.unique(array[:, column],
                                       return_inverse=True)[1]
    return mutual_info_classif(encoded, target,
                               discrete_features=discrete,
                               random_state=42)
