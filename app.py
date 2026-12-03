"""COVID-19 Sentiment AI — local-only Streamlit application."""


def main():
    import html
    from pathlib import Path
    import streamlit as st
    from src.app_data import MODEL_NAMES,DESCRIPTIONS,EXAMPLES,aggregate_data,input_fingerprint,verified_figure,verified_asset
    from src.inference import InferenceError,get_manager,LABELS

    ROOT=Path(__file__).resolve().parent
    st.set_page_config(page_title='COVID-19 Sentiment AI',page_icon='◈',layout='wide',initial_sidebar_state='expanded')
    st.html('''<style>
    .stApp {background:radial-gradient(ellipse at 85% 0%,#172642 0%,#0a1020 43%);}
    .block-container {max-width:1160px;padding-top:2.4rem;padding-bottom:3rem;}
    h1,h2,h3 {letter-spacing:-.035em;} h1 {font-size:clamp(2rem,4.2vw,3.35rem)!important;line-height:1.12!important;}
    p,li {line-height:1.65;} [data-testid="stSidebar"] {border-right:1px solid #24314b;background:#0c1426;}
    [data-testid="stSidebar"] .block-container {padding-top:2rem;}
    .eyebrow {font-size:.82rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:#91adff;margin-bottom:.9rem;}
    .hero-sub {font-size:1.15rem;color:#a9b9d6;margin:.5rem 0 1.2rem;}
    .intro {color:#b9c7df;max-width:780px;font-size:1rem;}
    .badge {display:inline-block;border:1px solid #33476d;border-radius:999px;padding:.3rem .75rem;font-size:.85rem;color:#b9cbff;margin:.3rem .45rem .8rem 0;background:#15213b;}
    .result {border:1px solid #35496e;border-left:4px solid #789aff;border-radius:14px;background:#121f37;padding:1.3rem 1.55rem;margin:.75rem 0 1.2rem;}
    .result.Positive {border-left-color:#55d6ad;background:#0d2929;} .result.Negative {border-left-color:#ff8997;background:#2b1b2c;}
    .result.Neutral {border-left-color:#91adff;} .result-label {color:#b9c7df;font-size:.85rem;text-transform:uppercase;letter-spacing:.1em;}
    .result-title {font-size:2rem;font-weight:700;margin:.2rem 0;}
    .subtle {color:#99abc9;font-size:.9rem;} .author {color:#b8c7df;font-size:.88rem;line-height:1.6;}
    [data-testid="stTextArea"] textarea {min-height:170px;line-height:1.65;font-size:1rem;border-radius:12px;}
    .stButton button {border-radius:9px;min-height:2.8rem;font-weight:650;}
    [data-testid="stMetricValue"] {font-size:1.9rem;} [data-testid="stMetric"] {background:#121c31;border:1px solid #263652;border-radius:12px;padding:1rem;}
    @media(max-width:700px){.block-container{padding:1.3rem 1rem 2rem;}h1{font-size:2.05rem!important;}.result{padding:1.1rem;}[data-testid="stMetric"]{margin-bottom:.5rem;}}
    </style>''')


    @st.cache_data(show_spinner=False)
    def comparison_data():
        return aggregate_data(ROOT)


    def clear_result():
        st.session_state.pop('prediction',None)
        st.session_state.pop('prediction_key',None)
        st.session_state.pop('safe_error',None)


    def set_example(name):
        st.session_state['tweet_text']=EXAMPLES[name]
        clear_result()


    with st.sidebar:
        st.html('<div class="eyebrow">Sentiment intelligence</div>')
        st.markdown('### COVID-19 Sentiment AI')
        st.caption('Deep Learning & NLP Intelligence')
        page=st.radio('Workspace',['Sentiment Analyzer','Model Comparison','Model Information','About'],label_visibility='collapsed',key='page')
        st.divider()
        st.markdown('**Local inference. Private inputs.**')
        st.caption('Your text is processed on this computer. Inputs are not saved as a prediction history.')
        st.html('<div class="author">AI Engineer :<br><strong>Ibrahem Ashraf Shaldoum</strong></div>')

    st.html('<div class="eyebrow">COVID-19 Twitter sentiment research</div>')
    st.title('COVID-19 Sentiment AI')
    st.html('<div class="hero-sub">Deep Learning & NLP Intelligence</div>')

    if page=='Sentiment Analyzer':
        st.html('<div class="intro">Explore how three deep learning models interpret sentiment in English text. Compare a recurrent baseline, a bidirectional LSTM and a fine-tuned transformer using genuine saved models.</div><div><span class="badge">Offline · CPU</span><span class="badge">3 sentiment classes</span><span class="badge">Validation-selected default</span></div>')
        with st.container(border=True):
            st.subheader('Analyze a message')
            model=st.selectbox('Choose a model',list(MODEL_NAMES),format_func=MODEL_NAMES.get,key='selected_model',on_change=clear_result)
            st.caption(DESCRIPTIONS[model])
            text=st.text_area('English text',height=190,placeholder='Type a tweet or a short message to analyze…',key='tweet_text',on_change=clear_result)
            st.caption(f'{len(text):,} / 10,000 characters · English text recommended')
            with st.expander('Try a synthetic example'):
                st.caption('Example names describe their intended tone. Predictions come from the selected trained model.')
                for column,name in zip(st.columns(3),EXAMPLES):
                    column.button(name,on_click=set_example,args=(name,),use_container_width=True,key='example_'+name)
            button=st.empty()
            clicked=button.button('Analyze sentiment',type='primary',use_container_width=True,key='predict')
            if clicked:
                clear_result()
                button.button('Analyzing…',disabled=True,use_container_width=True,key='busy_predict')
                with st.spinner('Loading the selected model if needed, then analyzing locally…',show_time=True):
                    try:
                        result=get_manager().predict(text,model)
                        st.session_state['prediction']=result.as_dict()
                        st.session_state['prediction_key']=input_fingerprint(text,model)
                    except InferenceError as exc:
                        st.session_state['safe_error']=(exc.error_code,exc.message)
                st.rerun()
        if st.session_state.get('safe_error'):
            code,message=st.session_state['safe_error']
            st.error(message,icon='⚠️')
            st.caption('Error: '+code)
        result=st.session_state.get('prediction')
        if result and st.session_state.get('prediction_key')==input_fingerprint(text,model):
            sentiment=result['predicted_class']
            st.html(f'<div class="result {sentiment}"><div class="result-label">Predicted sentiment · {html.escape(MODEL_NAMES[model])}</div><div class="result-title">{sentiment}</div><div class="subtle">A model estimate based on the text you provided.</div></div>')
            confidence,latency=st.columns(2)
            confidence.metric('Estimated confidence',f"{result['confidence']:.1%}")
            latency.metric('Inference latency',f"{result['inference_ms']:.1f} ms")
            st.markdown('#### Class probabilities')
            for label in LABELS:
                value=result['probabilities'][label]
                st.progress(value,text=f'{label} · {value:.2%}')
            st.caption(f"Local request: {result['request_ms']:.1f} ms · Model loading this request: {result['load_ms']:.1f} ms. Inference includes preprocessing/tokenization, CPU forward and probability conversion.")
            st.info('Confidence is an uncalibrated model probability, not a guarantee of correctness.')
        st.caption('Trained on COVID-era Twitter data. Sarcasm, slang, other languages and domain shifts can reduce reliability. Long text is truncated. Sentiment predictions are not medical advice.')

    elif page=='Model Comparison':
        st.subheader('Evidence, not assumptions')
        st.write('Frozen M7 results are loaded from verified aggregate reports. This page does not run training or test evaluation.')
        try:
            import pandas as pd
            data=comparison_data()
            partition=st.selectbox('Evaluation partition',['Validation','Internal test','External test'])
            fields=['accuracy','macro_precision','macro_recall','macro_f1','weighted_f1']
            rows=[]
            for model in MODEL_NAMES:
                if partition=='Validation':
                    scores=data['validation'][model]['validation_metrics'];coverage='4,086/4,086';status='Validation selection'
                else:
                    part='internal_test' if partition=='Internal test' else 'external_test'
                    scores=next(r for r in data['records'] if r['model_id']==model and r['partition']==part)
                    coverage=f"{scores['n_predicted']:,}/{scores['n_total']:,}"
                    status='Complete benchmark' if scores['benchmark_status']=='complete' else 'Conditional on successful predictions'
                rows.append(dict(Model=MODEL_NAMES[model],Coverage=coverage,Status=status,**{key.replace('_',' ').title():scores[key] for key in fields}))
            st.dataframe(pd.DataFrame(rows).set_index('Model'),use_container_width=True)
            if partition=='External test':
                st.warning('RNN and BiLSTM scores are conditional on 3,796/3,798 predictions. Two cleaned-empty inputs are explicitly rejected by each recurrent model. Their complete external benchmarks remain incomplete. DistilBERT covers all 3,798 records.')
            st.info('DistilBERT was selected using validation macro F1 before final test exposure. Test rankings do not change the deployment default. M7 retains its documented WARN status.')
            st.markdown('#### CPU latency and deployment size')
            comparison=pd.read_csv(verified_asset('reports/evaluation/m7/model_comparison.csv'))
            measurements=[]
            for model in MODEL_NAMES:
                row=comparison.loc[comparison.model_id==model].iloc[0]
                measurements.append(dict(Model=MODEL_NAMES[model],Median_ms=row.latency_median_ms,P95_ms=row.latency_p95_ms,
                    Model_MB=row.model_only_bytes/1e6,Deployment_MB=row.deployment_payload_bytes/1e6))
            st.dataframe(pd.DataFrame(measurements).set_index('Model'),use_container_width=True)
            st.caption('M7 direct CPU benchmark: same 100 validation inputs, batch 1, ten warmups. Stored payload sizes include required deployment resources; checkpoints and environment packages are excluded. App/worker timings may differ.')
            selected=st.selectbox('Inspect a model',list(MODEL_NAMES),format_func=MODEL_NAMES.get,key='comparison_model')
            if partition!='Validation':
                part='internal_test' if partition=='Internal test' else 'external_test'
                item=next(f for f in data['figures'] if Path(f['path']).name==selected+'_'+part+'_confusion.png')
                st.image(str(verified_figure(item)),caption=MODEL_NAMES[selected]+' — '+partition,use_container_width=True)
            with st.expander('Learning curves and cross-model figures'):
                for milestone,prefix in [('m4','rnn'),('m5','bilstm'),('m6','distilbert')]:
                    for curve in ['loss','accuracy']:
                        path=verified_asset(f'reports/figures/{milestone}/{prefix}_{curve}.png')
                        st.image(str(path),caption=MODEL_NAMES[prefix]+' — actual training/validation '+curve,use_container_width=True)
                for name in ['validation_vs_test.png','per_class_f1.png']:
                    item=next(f for f in data['figures'] if Path(f['path']).name==name)
                    st.image(str(verified_figure(item)),use_container_width=True)
        except InferenceError as exc:
            st.error(exc.message)

    elif page=='Model Information':
        st.subheader('Three ways to read sentiment')
        for model in MODEL_NAMES:
            with st.container(border=True):
                st.markdown('### '+MODEL_NAMES[model])
                st.write(DESCRIPTIONS[model])
                st.write('Raw text → saved WordPiece tokenizer → up to 128 tokens → CPU transformer → probabilities.' if model=='distilbert' else
                         'Shared offline cleaner → saved training-only Keras vocabulary → 28-token post-padding/truncation → CPU recurrent model → probabilities.')
        st.markdown('#### Input handling')
        st.write('English text is recommended. Inputs must contain text, stay within 10,000 Unicode characters and 40,000 UTF-8 bytes, and exclude unsafe control characters. Recurrent models reject inputs with no usable cleaned words. No default sentiment is invented for an invalid input.')
        st.markdown('#### Confidence and limitations')
        st.write('Confidence is the largest uncalibrated class probability. It is not a correctness guarantee. Sarcasm, mixed sentiment, slang, annotation ambiguity, language or domain shifts and truncated context can cause errors. These models describe sentiment; they provide no medical advice.')

    else:
        st.subheader('A reproducible NLP study')
        st.write('This academic project compares Simple RNN, BiLSTM and DistilBERT on COVID-19 Twitter sentiment: Negative, Neutral and Positive.')
        st.markdown('**AI Engineer : Ibrahem Ashraf Shaldoum**')
        st.markdown('#### Dataset and selection protocol')
        st.write('The preserved source contains 41,157 development records and 3,798 external records. Frozen eligibility and group-isolated splits yield 32,687 training, 4,086 validation and 4,085 internal test records. Validation macro F1 selects checkpoints and the default model; frozen tests describe generalization without retuning.')
        st.write('The original five sentiment labels collapse into Negative, Neutral and Positive. Development preprocessing excludes unusable records and isolates known duplicate/contamination groups. This does not prove complete semantic independence or broad population validity.')
        st.markdown('#### Local by design')
        st.write('Prediction uses trusted saved artifacts on CPU, one selected model at a time. Application startup does not require raw datasets. No prediction input history, automatic model downloads, training, authentication service or public hosting is introduced.')
        st.caption('Built with Streamlit · TensorFlow/Keras recurrent models · PyTorch/Hugging Face DistilBERT')


if __name__=='__main__':
    main()
