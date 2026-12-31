"""Do not give a previous cache namespace the next request's priority."""


def enter(pool, request):
    # Single-request service only. The real KV blocks and the engine's
    # matching rules are untouched. Keep just the active namespace.
    if request is None:
        return
    salt = request.cache_salt
    if getattr(pool, "_rake_scope", None) != salt:
        pool._rake_files = []
        pool._rake_previous = None
        pool._rake_scope = salt
