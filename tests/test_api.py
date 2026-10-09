import io
import json
import re

import fitz
from docx import Document

from rag_app.api import create_app


def test_health(settings, services):
    client = create_app(settings, services).test_client()
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json['vector_store'] == 'memory'
    assert response.json['llm_configured'] is True
    assert response.json['components']['embedding'] == {
        'configured': True, 'loaded': True, 'available': True}
    assert response.json['components']['vector_store']['available'] is True


def test_health_reports_degraded_component_without_loading_models(settings, services):
    services.documents.embedding_model.available = False
    client = create_app(settings, services).test_client()
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json['status'] == 'degraded'
    assert response.json['ok'] is False


def test_upload_chat_and_citations(settings, services):
    client = create_app(settings, services).test_client()
    upload = client.post('/api/upload', data={
        'file': (io.BytesIO('RAG 使用检索增强生成。'.encode()), 'notes.txt')
    }, content_type='multipart/form-data')
    assert upload.status_code == 201
    assert upload.json['status'] == 'READY'
    response = client.post('/api/chat', json={
        'doc_id': upload.json['doc_id'], 'question': 'RAG 如何检索？'
    })
    assert response.status_code == 200
    assert response.json['citations'][0]['filename'] == 'notes.txt'
    assert response.json['citations'][0]['chunk_id'].endswith(':00000')
    assert response.json['answer'].endswith('[1]')


def test_pdf_upload_preserves_page_in_citation(settings, services):
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), 'RAG retrieval evidence')
    payload = document.tobytes()
    document.close()
    client = create_app(settings, services).test_client()
    upload = client.post('/api/upload', data={
        'file': (io.BytesIO(payload), 'evidence.pdf')
    }, content_type='multipart/form-data')
    response = client.post('/api/chat', json={
        'doc_id': upload.json['doc_id'], 'question': 'RAG retrieval?'
    })
    assert upload.status_code == 201
    assert response.json['citations'][0]['page'] == 1


def test_docx_upload_is_indexed(settings, services):
    payload = io.BytesIO()
    document = Document()
    document.add_heading('RAG', level=1)
    document.add_paragraph('BM25 keyword retrieval evidence')
    document.save(payload)
    payload.seek(0)
    client = create_app(settings, services).test_client()
    upload = client.post('/api/upload', data={
        'file': (payload, 'evidence.docx')
    }, content_type='multipart/form-data')
    assert upload.status_code == 201
    assert upload.json['chunk_count'] == 2


def test_stream_returns_answer_citation_and_done(settings, services):
    client = create_app(settings, services).test_client()
    upload = client.post('/api/upload', data={
        'file': (io.BytesIO(b'RAG retrieval evidence.'), 'notes.txt')
    }, content_type='multipart/form-data')
    response = client.post('/api/chat/stream', json={
        'doc_id': upload.json['doc_id'], 'question': 'RAG?'
    })
    body = response.get_data(as_text=True)
    assert 'event: answer' in body
    assert 'event: citations' in body
    assert 'event: done' in body
    done_payload = re.search(r'event: done\ndata: (.+)', body)
    assert done_payload is not None
    timings = json.loads(done_payload.group(1))['timings_ms']
    assert {'query_rewrite', 'retrieval', 'reranking', 'llm', 'total'} <= set(timings)


def test_invalid_file_type(settings, services):
    client = create_app(settings, services).test_client()
    response = client.post('/api/upload', data={
        'file': (io.BytesIO(b'print(1)'), '../../attack.py')
    }, content_type='multipart/form-data')
    assert response.status_code == 400


def test_arbitrary_files_are_not_served(settings, services):
    client = create_app(settings, services).test_client()
    assert client.get('/.env').status_code == 404
    assert client.get('/app.py').status_code == 404


def test_chat_validation(settings, services):
    client = create_app(settings, services).test_client()
    assert client.post('/api/chat', json={}).status_code == 400
