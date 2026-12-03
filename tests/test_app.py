"""Streamlit controls with explicitly synthetic inference, no private artifacts."""
import importlib.util
import pytest
from pathlib import Path

pytestmark=pytest.mark.skipif(importlib.util.find_spec('streamlit') is None,reason='Streamlit app CI job')


def app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=20).run()


def test_startup_navigation_and_default():
    at=app()
    assert not at.exception
    assert at.selectbox(key='selected_model').value=='distilbert'
    assert at.text_area(key='tweet_text').value==''
    at.radio(key='page').set_value('Model Comparison').run()
    assert not at.exception and len(at.dataframe)>=2
    at.selectbox[0].set_value('External test').run()
    assert '3,796/3,798' in at.warning[0].value
    at.radio(key='page').set_value('About').run()
    assert not at.exception


def test_predictions_errors_and_stale_state(monkeypatch):
    from src import inference
    class SyntheticManager:
        def predict(self,text,model_id):
            inference.validate_input(text,model_id)
            if text=='the and 123' and model_id!='distilbert':raise inference.InferenceError('cleaned_empty')
            return inference.PredictionResult(1,model_id,'synthetic-test-only','Positive',.8,
                dict(Negative=.1,Neutral=.1,Positive=.8),2.,3.,0.,1.)
    monkeypatch.setattr(inference,'get_manager',lambda:SyntheticManager())
    at=app();at.button(key='predict').click().run()
    assert at.error and 'Enter some text' in at.error[0].value
    at.text_area(key='tweet_text').set_value('A safe synthetic test.').run()
    at.button(key='predict').click().run()
    assert not at.exception and at.metric[0].value=='80.0%'
    assert len(at.get('progress'))==3
    at.text_area(key='tweet_text').set_value('Changed input').run()
    assert not at.metric and 'prediction' not in at.session_state
    at.selectbox(key='selected_model').set_value('rnn').run()
    at.text_area(key='tweet_text').set_value('the and 123').run()
    at.button(key='predict').click().run()
    assert at.error and 'no usable words' in at.error[0].value
    at.button(key='example_Positive').click().run()
    assert at.text_area(key='tweet_text').value.startswith('I am grateful')
