from slowapi import Limiter
from slowapi.util import get_remote_address

"""
Singleton Limiter object

Rate limit configuration for incoming IP, for everyone, for every route
"""
limiter = Limiter(key_func=get_remote_address)
