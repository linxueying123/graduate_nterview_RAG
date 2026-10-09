"""HTTP API and safe static-file routes."""

import logging
import uuid
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge
from werkzeug.utils import secure_filename

from rag_app.core.config import Settings
from rag_app.core.errors import (DocumentNotFoundError, DocumentNotReadyError,
                                 RAGError, UnsupportedFileTypeError, ValidationError)
from rag_app.core.logging import configure_logging, request_id_context
from rag_app.models import DocumentStatus
from rag_app.services.container import ApplicationServices, create_services


logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None,
               services: ApplicationServices | None = None) -> Flask:
    settings = settings or Settings.from_env()
    configure_logging(settings.log_level)
    services = services or create_services(settings)
    project_root = Path(__file__).resolve().parents[2]
    static_dir = project_root / 'static'
    template_dir = project_root / 'templates'
    settings.upload_dir.mkdir(parents=True, exist_ok=True)

    app = Flask(__name__, static_folder=str(static_dir), template_folder=str(template_dir))
    app.config['MAX_CONTENT_LENGTH'] = settings.max_upload_bytes
    app.extensions['rag_services'] = services
    app.extensions['rag_settings'] = settings

    @app.before_request
    def assign_request_id() -> None:
        request_id_context.set(request.headers.get('X-Request-ID') or uuid.uuid4().hex)

    @app.after_request
    def add_request_id(response: Response) -> Response:
        response.headers['X-Request-ID'] = request_id_context.get()
        response.headers['X-Content-Type-Options'] = 'nosniff'
        return response

    @app.get('/')
    def index():
        return send_from_directory(template_dir, 'index.html')

    @app.get('/static/<path:filename>')
    def static_file(filename: str):
        return send_from_directory(static_dir, filename)

    @app.get('/health')
    @app.get('/api/status')
    def health():
        reranker = services.rag.reranker
        embedding = services.documents.embedding_model
        vector_store = services.documents.vector_store
        llm = services.rag.llm
        embedding_available = bool(getattr(embedding, 'available', True))
        reranker_available = bool(getattr(reranker, 'available', not reranker.enabled))
        status = 'degraded' if (not embedding_available or
                                (reranker.enabled and not reranker_available)) else 'ok'
        return jsonify({
            'status': status, 'ok': status == 'ok',
            'embedding_model': settings.embedding_model,
            'vector_store': settings.vector_store,
            'llm_configured': llm.configured,
            'reranker_enabled': reranker.enabled,
            'reranker_available': reranker_available,
            'components': {
                'embedding': {
                    'configured': True,
                    'loaded': bool(getattr(embedding, 'loaded', False)),
                    'available': embedding_available,
                },
                'vector_store': {
                    'configured': settings.vector_store,
                    'loaded': vector_store is not None,
                    'available': vector_store is not None,
                },
                'reranker': {
                    'configured': reranker.enabled,
                    'loaded': bool(getattr(reranker, 'loaded', False)),
                    'available': reranker_available,
                },
                'llm': {
                    'configured': llm.configured,
                    'loaded': bool(getattr(llm, 'loaded', False)),
                    'available': llm.configured,
                },
            },
        })

    @app.post('/api/upload')
    def upload():
        uploaded = request.files.get('file')
        if uploaded is None or not uploaded.filename:
            raise ValidationError('请选择要上传的文件。')
        original_name = Path(uploaded.filename).name
        extension = Path(original_name).suffix.lower()
        if extension not in settings.allowed_extensions:
            raise UnsupportedFileTypeError(f'不支持的文件类型：{extension or "无扩展名"}')
        safe_name = secure_filename(original_name)
        if not safe_name:
            safe_name = f'document{extension}'
        stored_path = settings.upload_dir / f'{uuid.uuid4().hex}_{safe_name}'
        uploaded.save(stored_path)
        record = services.documents.submit(stored_path, original_name)
        status_code = 202 if record.status == DocumentStatus.INDEXING else 201
        return jsonify({'ok': True, **record.to_dict()}), status_code

    @app.get('/api/documents/<doc_id>/status')
    def document_status(doc_id: str):
        return jsonify({'ok': True, **services.documents.get_status(doc_id).to_dict()})

    @app.delete('/api/documents/<doc_id>')
    def delete_document(doc_id: str):
        services.documents.delete(doc_id)
        return '', 204

    @app.post('/api/chat')
    def chat():
        body = request.get_json(silent=True) or {}
        question = str(body.get('question') or '').strip()
        doc_id = str(body.get('doc_id') or '').strip()
        if not question:
            raise ValidationError('question 不能为空。')
        _ensure_ready(services, doc_id)
        history = _validated_history(body.get('history'))
        response = services.rag.chat(question, doc_id, history)
        return jsonify({'ok': True, 'doc_id': doc_id, **response.to_dict()})

    @app.post('/api/chat/stream')
    def stream_chat():
        body = request.get_json(silent=True) or {}
        question = str(body.get('question') or '').strip()
        doc_id = str(body.get('doc_id') or '').strip()
        if not question:
            raise ValidationError('question 不能为空。')
        _ensure_ready(services, doc_id)
        history = _validated_history(body.get('history'))
        stream = stream_with_context(services.rag.stream_chat(question, doc_id, history))
        return Response(stream, mimetype='text/event-stream',
                        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify({'ok': False, 'error': f'文件超过 {settings.max_upload_mb} MB 限制。'}), 413

    @app.errorhandler(RAGError)
    def domain_error(error: RAGError):
        status = 400
        if isinstance(error, DocumentNotFoundError):
            status = 404
        elif isinstance(error, DocumentNotReadyError):
            status = 409
        return jsonify({'ok': False, 'error': str(error)}), status

    @app.errorhandler(Exception)
    def unexpected_error(error: Exception):
        if isinstance(error, HTTPException):
            return error
        logger.exception('unhandled_request_error type=%s', type(error).__name__)
        return jsonify({'ok': False, 'error': '服务器内部错误。',
                        'request_id': request_id_context.get()}), 500

    return app


def _ensure_ready(services: ApplicationServices, doc_id: str) -> None:
    if not doc_id:
        raise ValidationError('doc_id 不能为空。')
    record = services.documents.get_status(doc_id)
    if record.status != DocumentStatus.READY:
        raise DocumentNotReadyError(f'文档当前状态为 {record.status.value}。')


def _validated_history(value) -> list[dict[str, str]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValidationError('history 必须是数组。')
    output = []
    for item in value[-20:]:
        if not isinstance(item, dict):
            continue
        role = item.get('role')
        content = item.get('content')
        if role in {'user', 'assistant'} and isinstance(content, str):
            output.append({'role': role, 'content': content[:4000]})
    return output
