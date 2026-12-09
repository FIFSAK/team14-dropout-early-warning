"""Student dropout early-warning app (Team 14, MSc ML group project).

Loads the Week 3 T1 pipeline (Random Forest) and explains each prediction
with SHAP, grouped from one-hot columns back to the original fields.
Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from features import NOMINAL  # the pipeline also needs features.engineer

HERE = Path(__file__).parent
CONFIG = json.loads((HERE / 'models' / 'app_config.json').read_text())
LABELS = json.loads((HERE / 'code_labels.json').read_text())
CLASSES = CONFIG['classes']
DROPOUT = 0

SECTIONS = {
    'Programme and admission': ['Course', 'Application mode',
                                'Previous qualification',
                                'Daytime/evening attendance'],
    'Student': ['Age at enrollment', 'Gender', 'Marital status',
                'Scholarship holder', 'Displaced'],
    'Family background': ["Mother's qualification",
                          "Father's qualification",
                          "Mother's occupation", "Father's occupation"],
    'First-semester results': [
        'Curricular units 1st sem (enrolled)',
        'Curricular units 1st sem (evaluations)',
        'Curricular units 1st sem (approved)',
        'Curricular units 1st sem (grade)',
        'Curricular units 1st sem (credited)',
        'Curricular units 1st sem (without evaluations)'],
    'Entry cohort': ['Unemployment rate'],
}
SHORT = {
    'Curricular units 1st sem (enrolled)': 'Units enrolled (semester 1)',
    'Curricular units 1st sem (evaluations)': 'Exams taken (semester 1)',
    'Curricular units 1st sem (approved)': 'Units passed (semester 1)',
    'Curricular units 1st sem (grade)': 'Average grade, 0–20 (semester 1)',
    'Curricular units 1st sem (credited)': 'Units credited from earlier study',
    'Curricular units 1st sem (without evaluations)':
        'Units without any exam (semester 1)',
    'Unemployment rate': 'Unemployment rate at entry, %',
    'Daytime/evening attendance': 'Attendance',
}
BINARY = {'Daytime/evening attendance': ('evening', 'daytime'),
          'Gender': ('female', 'male'), 'Scholarship holder': ('no', 'yes'),
          'Displaced': ('no', 'yes')}


def label_of(field, code):
    """Return a short display label for a coded field value."""
    text = LABELS.get(field, {}).get(str(int(code)), str(int(code)))
    return text if len(text) <= 60 else text[:58] + '…'


@st.cache_resource
def load_model():
    """Load the pipeline and prepare the SHAP explainer and field groups."""
    pipe = joblib.load(HERE / 'models' / 't1_best_pipeline.joblib')
    explainer = shap.TreeExplainer(pipe['model'])
    names = pipe['prepare'].get_feature_names_out()
    names = names[pipe['select'].get_support()]
    fields = CONFIG['pipeline_inputs']
    groups = []
    for name in names:
        column = name.split('__', 1)[1]
        groups.append(next(f for f in fields
                           if column == f or column.startswith(f + '_')))
    used = list(dict.fromkeys(groups))
    to_field = np.zeros((len(names), len(used)))
    for j, group in enumerate(groups):
        to_field[j, used.index(group)] = 1
    return pipe, explainer, used, to_field


def start_value(field, preset):
    """Widget value for `field` when the form is (re)filled from a preset."""
    if field in NOMINAL:
        return int(preset.get(field, CONFIG['categories'][field][0]))
    spec = CONFIG['numeric'][field]
    value = preset.get(field, spec['median'])
    if field in BINARY:
        return BINARY[field][int(value)]
    if spec['values'] or field.endswith('(grade)'):
        return float(value)
    return int(value)


def fill_form(preset):
    """Populate the form fields with values from a preset or defaults."""
    for fields in SECTIONS.values():
        for field in fields:
            st.session_state[field] = start_value(field, preset)


def widget(field):
    """Create the appropriate Streamlit input for a field."""
    title = SHORT.get(field, field)
    if field in NOMINAL:
        return st.selectbox(title, CONFIG['categories'][field],
                            format_func=lambda c: label_of(field, c),
                            key=field)
    if field in BINARY:
        choice = st.radio(title, BINARY[field], horizontal=True, key=field)
        return BINARY[field].index(choice)
    spec = CONFIG['numeric'][field]
    if spec['values']:  # cohort-level field: only observed values
        return st.selectbox(title, spec['values'], key=field)
    if field.endswith('(grade)'):
        return st.number_input(title, 0.0, 20.0, step=0.1, key=field)
    return st.number_input(title, 0, int(spec['max']), step=1, key=field)


st.set_page_config(page_title='Dropout early warning', layout='wide')
st.title('Student dropout early warning')
st.write(
    'Estimates whether a student will **drop out**, still be **enrolled**'
    ' or **graduate**, using what is known after the **first semester**. '
    'The model is a Random Forest trained on 3,539 students of a Portuguese '
    'polytechnic (UCI dataset 697). On 885 held-out students it found 65% '
    'of dropouts, and 74% of its dropout flags were correct (macro-F1 '
    '0.63). Treat the result as a prompt for an advisor conversation, not '
    'a decision.')

pipe, explainer, used, to_field = load_model()
preset_name = st.selectbox('Start from', ['Typical student (medians)']
                           + list(CONFIG['presets']))
if st.session_state.get('loaded_preset') != preset_name:
    fill_form(CONFIG['presets'].get(preset_name, {}))
    st.session_state['loaded_preset'] = preset_name

with st.form('student'):
    values = {}
    columns = st.columns(2)
    for i, (section, fields) in enumerate(SECTIONS.items()):
        with columns[0 if i in (0, 1, 4) else 1]:
            st.subheader(section)
            for field in fields:
                values[field] = widget(field)
    submitted = st.form_submit_button('Predict', type='primary')

if submitted:
    enrolled = values['Curricular units 1st sem (enrolled)']
    passed = values['Curricular units 1st sem (approved)']
    if passed > enrolled:
        st.error('Units passed cannot exceed units enrolled.')
        st.stop()
    if passed == 0 and values['Curricular units 1st sem (grade)'] > 0:
        st.warning('In the data, the semester grade is 0 when no unit was '
                   'passed; the grade you entered is used as given.')
    row = {**CONFIG['defaults'], **values}
    frame = pd.DataFrame([row])[CONFIG['pipeline_inputs']]
    proba = pipe.predict_proba(frame)[0]
    pred = int(np.argmax(proba))

    left, right = st.columns([1, 2])
    with left:
        st.subheader('Prediction')
        st.metric('Most likely outcome', CLASSES[pred],
                  f'{proba[pred]:.0%} probability', delta_color='off')
        st.bar_chart(pd.Series(proba, index=CLASSES, name='probability'))
        risk = proba[DROPOUT]
        level = ('high' if risk >= .5 else 'moderate' if risk >= .3
                 else 'low')
        st.write(f'Dropout risk is **{level}** ({risk:.0%}). '
                 f'The average across students is about 33%.')

    with right:
        st.subheader('Why: contributions to the dropout risk')
        z = pipe[:-1].transform(frame)
        explanation = explainer(z)
        contributions = explanation.values[0, :, DROPOUT] @ to_field
        base = float(np.asarray(explanation.base_values)[0, DROPOUT])
        shown = np.empty(len(used), dtype=object)
        for j, field in enumerate(used):
            value = row[field]
            if field in NOMINAL:
                shown[j] = label_of(field, value)[:38]
            elif field in BINARY:
                shown[j] = BINARY[field][int(value)]
            else:
                shown[j] = float(value)
        names = [SHORT.get(f, f) for f in used]
        fig = plt.figure()
        shap.plots.waterfall(shap.Explanation(contributions, base, shown,
                                              feature_names=names),
                             max_display=10, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)
        order = np.argsort(-np.abs(contributions))[:3]
        reasons = [f"{names[j]} = {shown[j]} "
                   f"({'raises' if contributions[j] > 0 else 'lowers'} "
                   f"the risk by {abs(contributions[j]):.2f})"
                   for j in order]
        st.write('Starting from the average risk (E[f(x)]), each bar shows '
                 'how one field moves this student\'s dropout probability: '
                 'red bars raise it, blue bars lower it. Largest effects: '
                 + '; '.join(reasons) + '.')
        st.caption('SHAP values from the Random Forest, in probability '
                   'points; contributions of one-hot columns are summed per '
                   'field.')

st.divider()
st.caption('Team 14 (Group 1), MSc Machine Learning group project. The model '
           'cannot see reasons for leaving that are outside academic '
           'records (health, family, work, transfer), so a low risk is not '
           'a guarantee.')
