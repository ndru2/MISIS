from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / 'src/pdfscan/web/app.py'


def mock_api(monkeypatch):
    calls = []
    def post(url, *, json, **kwargs):
        calls.append(json)
        return httpx.Response(200, request=httpx.Request('POST', url), json={
            'answer': 'Нет подтверждений', 'generation_mode': 'no_evidence',
            'profile': {'methods': json['methods'],
                        'graph_settings': {'backend': json.get('graph_backend')}},
        })
    monkeypatch.setattr(httpx, 'post', post)
    monkeypatch.setenv('RAG_GRAPH_BACKEND', 'query_subgraph')
    return calls


def test_web_defaults_to_full_hybrid_and_sends_selected_graph_backend(monkeypatch):
    calls = mock_api(monkeypatch)
    app = AppTest.from_file(APP).run()
    assert not app.exception
    assert app.multiselect[0].value == ['vector', 'bm25', 'graph']
    assert app.selectbox(key='graph_backend').value == 'query_subgraph'
    app.chat_input[0].set_value('Как углерод влияет на температуру плавления?').run()
    assert not app.exception
    assert calls[-1]['graph_backend'] == 'query_subgraph'
    assert calls[-1]['methods'] == ['vector', 'bm25', 'graph']
    assert any('Две GNN' in caption.value for caption in app.caption)
    app.selectbox(key='graph_backend').set_value('heuristic').run()
    app.chat_input[0].set_value('Как влияет температура?').run()
    assert not app.exception
    assert calls[-1]['graph_backend'] == 'heuristic'


def test_web_flat_search_does_not_send_graph_configuration(monkeypatch):
    calls = mock_api(monkeypatch)
    app = AppTest.from_file(APP).run()
    app.multiselect[0].set_value(['vector', 'bm25']).run()
    assert app.selectbox(key='graph_backend').disabled
    app.chat_input[0].set_value('Как влияет температура?').run()
    assert not app.exception
    assert 'graph_backend' not in calls[-1]


def test_web_explicit_fallback_preserves_original_backend_after_sidebar_change(monkeypatch):
    calls = mock_api(monkeypatch)
    app = AppTest.from_file(APP).run()
    app.chat_input[0].set_value('Как влияет углерод?').run()
    app.selectbox(key='graph_backend').set_value('heuristic').run()
    app.multiselect[0].set_value(['graph']).run()
    app.button(key='fallback-1').click().run()
    assert not app.exception
    assert len(calls) == 2
    assert calls[-1]['allow_llm_fallback'] is True
    assert calls[-1]['graph_backend'] == 'query_subgraph'
    assert calls[-1]['methods'] == ['vector', 'bm25', 'graph']
