from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_caddy_gateway_security_contract():
    config = (ROOT / "configs" / "Caddyfile").read_text()

    assert "{$PUBLIC_HOSTNAME}" in config
    assert "basic_auth" in config
    assert "{$PUBLIC_AUTH_PASSWORD_HASH}" in config
    assert "max_size {$PUBLIC_UPLOAD_MAX_SIZE:2GB}" in config
    assert "Strict-Transport-Security" in config
    assert 'X-Content-Type-Options "nosniff"' in config
    assert 'X-Frame-Options "DENY"' in config
    assert "reverse_proxy api:8100" in config
    assert "@internal_docs path /docs /docs/* /redoc /redoc/* /openapi.json" in config


def test_only_caddy_publishes_standard_web_ports():
    compose = (ROOT / "docker-compose.yml").read_text()

    assert '"${PUBLIC_BIND_ADDR:-0.0.0.0}:80:80"' in compose
    assert '"${PUBLIC_BIND_ADDR:-0.0.0.0}:443:443"' in compose
    assert compose.count(":80:80") == 1
    assert compose.count(":443:443") == 2  # TCP and HTTP/3 UDP, both Caddy.


def test_password_hash_escaping_is_documented():
    env_example = (ROOT / ".env.example").read_text()
    operations = (ROOT / "docs" / "08-operations.md").read_text()

    assert "Double every $ as $$" in env_example
    assert "PUBLIC_AUTH_PASSWORD_HASH=$$2a$$14$$..." in operations
    assert "Docker Compose interprets single-dollar sequences" in operations
