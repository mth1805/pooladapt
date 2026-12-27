"""Public demo admission and authored sentence-quality regressions; no network."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import anyio
import pytest
from starlette.requests import Request

from ..cloud.runtime import guest_admission
from ..monitoring.postgres import PostgresTraceStore, RequestReservation
from ..adapters.groq import complete_quote_choices
from .test_postgres import ScriptDatabase, admission


@pytest.fixture(autouse=True)
def fictional_database_identity(monkeypatch):
    monkeypatch.setenv('POOLADAPT_DATABASE_URL','postgresql://fictional-offline-test')


def test_guest_single_flight_uses_authoritative_principal_lock():
    def answer(sql, args):
        if 'runtime_state' in sql: return ({'active':True},)
        if "status='reserved'" in sql: return (1,)
        return None
    database = ScriptDatabase(answer)
    with pytest.raises(ValueError,match='GUEST_REQUEST_IN_FLIGHT'):
        admission(PostgresTraceStore(database,'guest_'+'a'*64))
    assert not any(sql.startswith(('INSERT','UPDATE')) for sql,_ in database.calls)
    assert any(args==('flight-guest_'+'a'*64,) for _,args in database.calls)


def test_cpu_handoff_is_exactly_once_and_payload_bound():
    principal='guest_'+'b'*64
    row=['cpu-admission','reserved',{'fingerprint':'digest','scope_limits':{'daily':{'generation':3}},'prepaid_generation':True},30,['daily']]
    database=ScriptDatabase(lambda sql,args:tuple(row) if sql.startswith('SELECT') else None)
    store=PostgresTraceStore(database,principal)
    reserved=store.adopt('a'*32,'digest','gpu-owner')
    assert isinstance(reserved,RequestReservation) and reserved.maximum==30
    reserved.reserve('generation')
    assert not any('allowance' in sql for sql,_ in database.calls)
    row[0]='gpu-owner'
    with pytest.raises(ValueError,match='EXECUTION_OUTCOME_UNKNOWN'):store.adopt('a'*32,'digest','other-owner')
    with pytest.raises(ValueError,match='GUEST_ADMISSION_REQUIRED'):store.adopt('a'*32,'different','gpu-owner')
    assert all(principal in args for sql,args in database.calls if 'executions' in sql)


def request(body):
    data=json.dumps(body).encode()
    async def receive():return {'type':'http.request','body':data,'more_body':False}
    return Request({'type':'http','method':'POST','path':'/admission/query','headers':[]},receive)


@pytest.mark.parametrize('generate',[False,True])
def test_cpu_reserves_same_existing_daily_scope_and_bounded_guest_quota(generate):
    store=Mock(principal='guest_'+'b'*64)
    body={'query':'Authored financial question','corpus_id':'fiqa','strategy_id':'ANCHOR','fixed_k':20,
          'client_request_id':'a'*32,'generation_mode':'answer' if generate else 'evidence_only',
          'limits':{'ce_attempt_pairs':20,'logical_ce_pairs':20}}
    async def run():return await guest_admission(request(body),store)
    response=anyio.run(run)
    assert response.status_code==200
    args=store.admit.call_args.kwargs
    assert args['maximum']==30 and args['owner']=='cpu-admission'
    daily=[(s,c,l) for s,(c,l) in args['scopes'].items() if s.startswith('user-') and 'guest_' not in s]
    assert len(daily)==1 and daily[0][2]['estimated_microusd']<=800000
    guest=[(c,l) for s,(c,l) in args['scopes'].items() if s.startswith('user-guest_')][0]
    assert guest[1]['queries']==5 and guest[1]['generation']==3
    assert guest[0].get('generation',0)==int(generate)
    assert guest[0]['estimated_microusd']>=142560


def test_quota_failure_returns_before_any_gpu_or_provider_dependency():
    store=Mock(principal='guest_'+'c'*64)
    store.admit.side_effect=ValueError('USER_SPENDING_ALLOWANCE_EXHAUSTED')
    body={'query':'Authored science question','corpus_id':'scifact','strategy_id':'POOLADAPT_AGENTIC','client_request_id':'c'*32}
    async def run():return await guest_admission(request(body),store)
    response=anyio.run(run)
    assert response.status_code==409 and json.loads(response.body)['detail']=='USER_SPENDING_ALLOWANCE_EXHAUSTED'
    assert [call[0] for call in store.mock_calls]==['admit']


@pytest.mark.parametrize('question', ['Why diversify an investment portfolio?','How can diversification change investment risk?'])
def test_short_direct_sentence_beats_long_numerical_illustration(question):
    text=('Diversification reduces risk. Suppose a made-up portfolio gains 12 percent while a benchmark gains 8 percent. '
          'For example, this imaginary investment portfolio has 100 different shares and 20 bonds.')
    choices=complete_quote_choices(text,question)
    assert choices==['Diversification reduces risk.']


@pytest.mark.parametrize('question,text,expected',[
    ('Does a large vitamin dose prevent fractures?','Vitamin D may help maintain bone health, but a large dose did not reduce fractures.','did not reduce'),
    ('Can obesity cause insulin resistance?','Obesity was associated with insulin resistance; this observational study did not establish causation.','did not establish causation'),
    ('What happens to interest earned on savings?','Compound interest includes interest earned on previously accumulated interest.','previously accumulated'),
    ('What will my bank balance be tomorrow?','The supplied evidence does not contain personal bank balances.','does not contain'),
])
def test_authored_science_finance_and_negative_questions_preserve_full_qualifiers(question,text,expected):
    choices=complete_quote_choices(text,question)
    assert choices==[text] and expected in choices[0]


def test_similar_sentences_with_opposite_polarity_are_not_deduplicated():
    text='The treatment reduced fracture risk. The treatment did not reduce fracture risk.'
    assert len(complete_quote_choices(text,'Did the treatment reduce fracture risk?'))==2

def test_direct_quote_remains_first_when_introduction_repeats_more_query_words():
    intro='Although a diversified portfolio can yield higher returns than a benchmark, that is not the main reason why investors diversify their portfolios.'
    text=intro+' Diversification reduces risk. It is important to understand the investment context before making decisions.'
    assert complete_quote_choices(text,'Why do investors diversify their portfolios?')[0]=='Diversification reduces risk.'


def test_sentence_options_do_not_cut_at_common_abbreviations():
    text='The U.S. bond market includes government securities.'
    assert complete_quote_choices(text,'What does the bond market include?')==[text]

def test_f78_scope_cannot_raise_the_explicit_validation_limits():
    from ..cloud.preflight import validation_limits
    limits={'queries':10,'ce_pairs':400,'generation':6,'initializations':2,'gpu_seconds':1200,'estimated_microusd':500000}
    assert validation_limits({'campaign_kind':'f78','campaign_limits':limits})==limits
    for key in limits:
        with pytest.raises(ValueError,match='LIVE_CAMPAIGN_LIMITS_INVALID'):
            validation_limits({'campaign_kind':'f78','campaign_limits':limits|{key:limits[key]+1}})
