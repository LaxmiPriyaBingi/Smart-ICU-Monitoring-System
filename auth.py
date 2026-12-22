"""auth.py - role check used by every protected route (new file).
Your original code only checked the role in some routes, and /nurse ran its database query BEFORE the check."""
from functools import wraps

from flask import jsonify, redirect, request, session


def login_required(*roles):
    """@login_required()                 any logged-in user
       @login_required('nurse','doctor') only these roles"""
    def deco(fn):
        @wraps(fn)
        def wrapper(*a, **kw):
            role = session.get("role")
            ok = role is not None and (not roles or role in roles)
            if not ok:
                if request.path.startswith(("/api/", "/auto_")):
                    return jsonify({"error": "not allowed", "login": role is None}), 401 if role is None else 403
                return redirect("/")
            return fn(*a, **kw)
        return wrapper
    return deco
