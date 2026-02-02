"""
Simple CTC-based CAPTCHA solver training package
"""

from .utils import generate_captcha, generate_and_save_captchas, random_text, DEFAULT_CHARSET

__all__ = [
    "generate_captcha",
    "generate_and_save_captchas",
    "random_text",
    "DEFAULT_CHARSET"
]

__version__ = "0.1.0"