"""Real-model Streamlit AppTest acceptance; synthetic public input only."""
import json
import urllib.request
from streamlit.testing.v1 import AppTest
from src.config import PROJECT_ROOT as ROOT
from src.app_data import EXAMPLES
from src.inference import get_manager

def run():
    out=ROOT/'reports/manifests/m8/ui_acceptance.json'
    if out.exists(): raise ValueError('Preserve existing UI acceptance')
    at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=180).run()
    assert not at.exception
    at.button(key='predict').click().run()
    assert at.error and 'Enter some text' in at.error[0].value
    records=[]
    try:
        for model in ['distilbert','rnn','bilstm']:
            at.selectbox(key='selected_model').set_value(model).run()
            assert 'prediction' not in at.session_state
            at.text_area(key='tweet_text').set_value(EXAMPLES['Positive']).run()
            at.button(key='predict').click().run()
            assert not at.exception and not at.error
            result=dict(at.session_state['prediction'])
            assert result['model_id']==model and len(at.get('progress'))==3 and at.metric
            records.append(result)
        at.text_area(key='tweet_text').set_value('the and 123').run()
        at.button(key='predict').click().run()
        assert at.error and 'no usable words' in at.error[0].value
        for page in ['Model Comparison','Model Information','About']:
            at.radio(key='page').set_value(page).run()
            assert not at.exception
        at.radio(key='page').set_value('Model Comparison').run()
        at.selectbox[0].set_value('External test').run()
        assert '3,796/3,798' in at.warning[0].value
    finally: get_manager().close()
    record=dict(status='PASS',method='Streamlit AppTest with genuine saved models',predictions=records,
                blank_error=True,cleaned_empty_error=True,stale_result_cleared=True,all_pages=True,
                external_coverage_warning=True,health_status=urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health').status,
                visual_acceptance='PENDING: no screenshots or viewport rendering claimed')
    out.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print('REAL_APPTEST_PASS')
if __name__=='__main__':run()
