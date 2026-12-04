import re
from typing import Callable
from requests import Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request


class StripBackendPrefixMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, prefix: str = "/backend"):
        super().__init__(app)
        if not prefix.startswith("/"):
            prefix = "/" + prefix
        # normalize prefix (no trailing slash)
        self.prefix = prefix.rstrip("/")

        # precompile pattern for performance
        self._prefix_re = re.compile(rf"^(?:{re.escape(self.prefix)})+", re.IGNORECASE)

    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        try:
            original_path: str = request.scope.get("path", "") or ""
            # keep original for downstream logs/debugging
            request.scope["original_path"] = original_path

            # If path doesn't start with the prefix at all -> nothing to do
            if original_path and original_path.startswith(self.prefix):
                # Remove all *consecutive* prefix occurrences
                # e.g. /backend/backend/auth -> /auth
                # The regex above will match repeated occurrences like "/backend/backend"
                stripped = self._prefix_re.sub("", original_path)

                # Ensure leading slash and normalize duplicate slashes
                if not stripped:
                    new_path = "/"
                else:
                    # guarantee leading slash
                    if not stripped.startswith("/"):
                        stripped = "/" + stripped
                    # collapse multiple slashes into one
                    new_path = re.sub(r"/{2,}", "/", stripped)

                # set new path in scope and raw_path (bytes)
                request.scope["path"] = new_path
                request.scope["raw_path"] = new_path.encode("utf-8")

            return await call_next(request)

        except Exception as e:
            print(f"Unhandled exception in middleware: {str(e)}")
            raise e
        


