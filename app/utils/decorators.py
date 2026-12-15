from functools import wraps

from flask import abort
from flask_login import current_user, login_required


def role_required(*roles):

    def decorator(function):

        @wraps(function)
        @login_required
        def wrapped_function(*args, **kwargs):

            if not current_user.is_active:

                abort(403)

            if current_user.role not in roles:

                abort(403)

            return function(*args, **kwargs)

        return wrapped_function

    return decorator