'''Domain exceptions exposed as safe API errors.'''


class RAGError(Exception):
    '''Base class for expected application failures.'''


class UnsupportedFileTypeError(RAGError):
    pass


class DocumentParseError(RAGError):
    pass


class IndexBuildError(RAGError):
    pass


class RetrievalError(RAGError):
    pass


class LLMError(RAGError):
    pass


class DocumentNotReadyError(RAGError):
    pass


class DocumentNotFoundError(RAGError):
    pass


class ValidationError(RAGError):
    pass

