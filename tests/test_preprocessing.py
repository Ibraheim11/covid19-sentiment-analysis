"""Synthetic transforms in CI; actual frozen NLTK integration is local-only."""

import pytest
from src import preprocessing as p


class Tagger:
    def tag(self, tokens):
        return [(t, 'VBG' if t == 'running' else 'NNS') for t in tokens]


class Lemma:
    def lemmatize(self, token, pos):
        return {'dogs':'dog', 'running':'run'}.get(token,token)


@pytest.fixture
def synthetic_resources(monkeypatch):
    monkeypatch.setattr(p,'offline_resources',lambda: ({'the','and','i','can','will','shall','this','are','a','to'},Tagger(),Lemma(),'synthetic'))


@pytest.mark.parametrize('text,expected',[
    ('not no nor never','not no nor never'),
    ("I can’t go; I won't buy; I cannot recommend this",'not go not buy not recommend'),
    ('<b>GOOD</b> &amp; <script>bad()</script><style>bad</style> food','good food'),
    ('good https://example.invalid/not?q=1 food @person','good food'),
    ('#StayHome #food_bank','stayhome food bank'),
    ('Food 123! covid19; ٣','food covid'),
    ('dogs running','dog run'),
    ('cafe\u0301 العربية','café العربية'),
    ('food\t\tbank\n now','food bank now'),
    ('the and https://example.invalid @someone 123',''),
    ('',''),('  ','')])
def test_transform(synthetic_resources,text,expected):
    result=p.preprocess_recurrent(text)
    assert result.cleaned_text==expected
    assert result.status==('ok' if expected else 'cleaned_empty')
    assert result.raw_char_count==len(text)


def test_emoji(synthetic_resources):
    result=p.preprocess_recurrent('food 🙂')
    assert 'slightly smiling face' in result.cleaned_text
    assert '🙂' not in result.cleaned_text


@pytest.mark.parametrize('value',[None,4,b'food',[], 'a\x00b','a\x01b'])
def test_invalid(value):
    with pytest.raises(p.InvalidInputError):
        p.preprocess_recurrent(value)


def test_missing_resources(monkeypatch):
    from scripts import provision_nltk
    p.offline_resources.cache_clear()
    def missing():
        raise FileNotFoundError('synthetic missing')
    monkeypatch.setattr(provision_nltk,'verify_resources',missing)
    with pytest.raises(p.ResourceError,match='Offline'):
        p.preprocess_recurrent('food')
    p.offline_resources.cache_clear()


@pytest.mark.compatibility
def test_real_offline_resources(monkeypatch):
    import nltk
    monkeypatch.setattr(nltk,'download',lambda *a,**k:pytest.fail('Unexpected download'))
    p.offline_resources.cache_clear()
    assert p.preprocess_recurrent('Dogs are running. I cannot buy food!').cleaned_text=='dog run not buy food'
    assert p.preprocess_recurrent('not no nor never').tokens==('not','no','nor','never')
    assert p.preprocess_recurrent('the and 123').status=='cleaned_empty'
