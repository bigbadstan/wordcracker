"""Google verification contract, without contacting a provider or using real identities."""
from types import SimpleNamespace
import json
import time

import pytest

from scripts import accounts


@pytest.fixture
def signed(monkeypatch):
    jwt = pytest.importorskip("google.auth.jwt")
    from google.auth import crypt
    from google.auth.transport import requests
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives import serialization

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    certificates = json.dumps({"test-key": public.decode("ascii")}).encode()
    signer = crypt.RSASigner(key, key_id="test-key")

    def local_keys(self, url, **kwargs):
        assert url.startswith("https://www.googleapis.com/") and kwargs.get("timeout") == 6
        return SimpleNamespace(status=200, data=certificates)

    monkeypatch.setattr(requests.Request, "__call__", local_keys)

    def make(**kwargs):
        now = int(time.time())
        claims = {"iss": "https://accounts.google.com", "aud": "client", "sub": "account",
                  "iat": now - 1, "exp": now + 200}
        return jwt.encode(signer, {**claims, **kwargs}).decode("ascii")
    return make


def test_google_verifier_with_local_test_keys(signed):
    assert accounts._verify(signed(), "client")["sub"] == "account"
    for token in (signed(aud="different"), signed(iss="untrusted"), signed(exp=1), "bad"):
        with pytest.raises(accounts.Denied) as denied:
            accounts._verify(token, "client")
        assert denied.value.status == 401
