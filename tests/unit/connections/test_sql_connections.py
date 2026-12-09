"""How the SQL connections connect: TLS settings and certificate files, time limits, and what each refuses."""

import gc
import os
import shutil
import ssl
import stat
from pathlib import Path
from unittest.mock import MagicMock

import psycopg
import pytest
from pydantic import ValidationError

from dynamiq.connections import AWSRedshift, BigQueryOAuth2, ClickHouse, MySQL, PostgreSQL
from dynamiq.connections.connections import ApacheAGE, ClickHouseSSL, PostgreSQLSSL, SSHTunnel

CA = "-----BEGIN CERTIFICATE-----\nca\n-----END CERTIFICATE-----\n"
CERT = "-----BEGIN CERTIFICATE-----\nclient\n-----END CERTIFICATE-----\n"
KEY = "-----BEGIN PRIVATE KEY-----\nkey\n-----END PRIVATE KEY-----\n"
# A tunnel as the platform stores one with a connection, which names its port and its key's passphrase only when set.
TUNNEL = {
    "host": "bastion.example.com",
    "port": 2222,
    "user": "ubuntu",
    "private_key": KEY,
    "private_key_passphrase": "s3cret-passphrase",
}
TUNNELLED = [(PostgreSQL, {}), (ApacheAGE, {}), (MySQL, {}), (ClickHouse, {"host": "ch"})]


@pytest.fixture
def psycopg_connect(mocker):
    """psycopg.connect, which reads the certificate files it is given while it connects, as libpq does. libpq's
    sslrootcert=system names no file."""
    seen = {}

    def connect(**params):
        seen["params"] = params
        seen["files"] = {
            name: (Path(params[name]).read_text(), stat.S_IMODE(os.stat(params[name]).st_mode))
            for name in ("sslrootcert", "sslcert", "sslkey")
            if name in params and params[name] != "system"
        }
        connection = MagicMock()
        connection.adapters = psycopg.adapt.AdaptersMap(psycopg.adapters)
        return connection

    mocker.patch("psycopg.connect", side_effect=connect)
    return seen


def test_postgresql_connects_ready_for_a_pooler_and_within_a_time_limit(psycopg_connect):
    PostgreSQL(host="db", database="shop", user="codex", password="pw").connect()

    params = psycopg_connect["params"]
    assert params["prepare_threshold"] is None
    assert params["connect_timeout"] == 30
    assert "sslmode" not in params


def test_postgresql_verifies_the_server_with_the_certificate_files_it_is_given(psycopg_connect):
    connection = PostgreSQL(
        host="db",
        database="shop",
        user="codex",
        password="pw",
        ssl=PostgreSQLSSL(mode="verify-full", root_cert=CA, cert=CERT, key=KEY),
    )

    client = connection.connect()

    params = psycopg_connect["params"]
    assert params["sslmode"] == "verify-full"
    assert psycopg_connect["files"] == {"sslrootcert": (CA, 0o600), "sslcert": (CERT, 0o600), "sslkey": (KEY, 0o600)}
    paths = [params[name] for name in ("sslrootcert", "sslcert", "sslkey")]
    # libpq reads them again to cancel a query, over a connection of its own.
    assert all(os.path.exists(path) for path in paths)
    del client
    gc.collect()
    # No key stays on disk once the connection is gone.
    assert not any(os.path.exists(path) for path in paths)


def test_postgresql_mode_alone_names_no_files(psycopg_connect):
    PostgreSQL(host="db", database="shop", user="codex", password="pw", ssl={"mode": "require"}).connect()

    assert psycopg_connect["params"]["sslmode"] == "require"
    assert psycopg_connect["files"] == {}


def test_postgresql_deletes_the_files_when_it_fails_to_connect(mocker):
    paths = []

    def refuse(**params):
        paths.append(params["sslkey"])
        raise psycopg.OperationalError("certificate verify failed")

    mocker.patch("psycopg.connect", side_effect=refuse)
    connection = PostgreSQL(host="db", ssl=PostgreSQLSSL(mode="require", cert=CERT, key=KEY))

    with pytest.raises(ConnectionError, match="certificate verify failed"):
        connection.connect()
    assert not os.path.exists(paths[0])


@pytest.mark.parametrize(
    "settings, files",
    [
        ({"mode": "verify-full"}, {}),
        ({"mode": "verify-ca"}, {}),
        ({"mode": "require", "cert": CERT}, {"sslcert": (CERT, 0o600)}),
        ({"mode": "require", "key": KEY}, {"sslkey": (KEY, 0o600)}),
    ],
)
def test_postgresql_leaves_what_its_tls_settings_leave_out_to_libpq(psycopg_connect, settings, files):
    """libpq looks for what the settings leave out in its own files, such as ~/.postgresql/root.crt, and doesn't
    connect without them. A connection loads with the workflow that holds it, which a refusal here would stop whole."""
    PostgreSQL(host="db", ssl=settings).connect()

    assert psycopg_connect["params"]["sslmode"] == settings["mode"]
    assert "sslrootcert" not in psycopg_connect["params"]
    assert psycopg_connect["files"] == files


def test_postgresql_verifies_with_the_authorities_the_system_trusts_by_their_file(psycopg_connect, mocker, tmp_path):
    """libpq's own sslrootcert=system reads OpenSSL's default paths, which psycopg's binary package sets to a directory
    of its build, so the system's bundle goes by the path Python's ssl module finds."""
    bundle = tmp_path / "ca-certificates.crt"
    bundle.write_text(CA)
    paths = ssl.DefaultVerifyPaths(str(bundle), None, "SSL_CERT_FILE", str(bundle), "SSL_CERT_DIR", "")
    mocker.patch("ssl.get_default_verify_paths", return_value=paths)

    PostgreSQL(host="db", ssl={"mode": "verify-full", "root_cert": "system"}).connect()

    assert psycopg_connect["params"]["sslrootcert"] == str(bundle)


@pytest.mark.parametrize(
    "mode, cafile",
    [
        ("verify-full", None),
        ("verify-ca", "/etc/ssl/certs/ca-certificates.crt"),
        ("require", "/etc/ssl/certs/ca-certificates.crt"),
    ],
)
def test_postgresql_leaves_system_to_libpq_without_a_bundle_or_with_a_weaker_mode(
    psycopg_connect, mocker, mode, cafile
):
    """libpq takes sslrootcert=system with verify-full alone, and refuses any other mode, naming verify-full: a
    certificate any public authority signed proves little without its name."""
    paths = ssl.DefaultVerifyPaths(cafile, None, "SSL_CERT_FILE", "", "SSL_CERT_DIR", "")
    mocker.patch("ssl.get_default_verify_paths", return_value=paths)

    PostgreSQL(host="db", ssl={"mode": mode, "root_cert": "system"}).connect()

    assert psycopg_connect["params"]["sslrootcert"] == "system"
    assert psycopg_connect["files"] == {}


def test_postgresql_refuses_a_tls_mode_libpq_lacks():
    with pytest.raises(ValidationError, match="'verify-ca' or 'verify-full'"):
        PostgreSQLSSL(mode="sometimes")


@pytest.mark.parametrize("connection", [PostgreSQL, ApacheAGE])
@pytest.mark.parametrize("ssl", [KEY, [{"mode": "require", "key": KEY}]])
def test_postgresql_keeps_its_key_out_of_validation_errors(connection, ssl):
    """A connection loads from YAML or the platform as a whole, and pydantic hides inputs as the outer model says.
    Pydantic quotes an input with its line feeds escaped, so the key's first line is what would show."""
    with pytest.raises(ValidationError) as refused:
        connection(host="db", ssl=ssl)
    assert "PRIVATE KEY" not in str(refused.value)


@pytest.mark.parametrize("connection, fields", TUNNELLED)
def test_a_connection_reads_the_ssh_tunnel_the_platform_stores(connection, fields):
    tunnel = connection(**fields, ssh_tunnel=TUNNEL).ssh_tunnel
    least = connection(**fields, ssh_tunnel={"host": "bastion.example.com", "user": "ubuntu"}).ssh_tunnel

    assert (tunnel.host, tunnel.port, tunnel.user) == ("bastion.example.com", 2222, "ubuntu")
    assert (tunnel.private_key, tunnel.private_key_passphrase) == (KEY, "s3cret-passphrase")
    assert (least.port, least.private_key, least.private_key_passphrase) == (22, None, None)


@pytest.mark.parametrize("connection, fields", TUNNELLED)
@pytest.mark.parametrize(
    "tunnel",
    [
        {"host": "bastion.example.com", "private_key": KEY},
        {"host": "bastion.example.com", "user": "ubuntu", "port": "ssh", "private_key": KEY},
        KEY,
    ],
)
def test_a_connection_refuses_an_ssh_tunnel_it_cannot_read_without_showing_the_key(connection, fields, tunnel):
    with pytest.raises(ValidationError, match="ssh_tunnel") as refused:
        connection(**fields, ssh_tunnel=tunnel)
    assert "PRIVATE KEY" not in str(refused.value)


def test_an_ssh_tunnel_and_tls_settings_keep_their_keys_out_of_their_reprs():
    """A connection's repr names only its id and type, but these are repr'd on their own too, as in a traceback's
    local variables."""
    tunnel = SSHTunnel(**TUNNEL)

    assert "PRIVATE KEY" not in repr(tunnel) and "s3cret-passphrase" not in repr(tunnel)
    assert "PRIVATE KEY" not in repr(PostgreSQLSSL(mode="require", cert=CERT, key=KEY))


def test_mysql_connects_one_statement_at_a_time_within_a_time_limit(mocker):
    from mysql.connector.constants import ClientFlag

    connect = mocker.patch("mysql.connector.connect")

    MySQL(host="db", database="shop", user="codex", password="pw").connect()

    params = connect.call_args.kwargs
    assert params["client_flags"] == [-ClientFlag.MULTI_STATEMENTS]
    assert params["connection_timeout"] == 30


def test_redshift_returns_intervals_as_text(psycopg_connect):
    connection = AWSRedshift(host="wh", database="dev", user="codex", password="pw").connect()

    interval = psycopg.adapters.types["interval"].oid
    # psycopg's C build puts its own TextLoader in place of the Python one.
    assert connection.adapters.get_loader(interval, psycopg.pq.Format.TEXT).__name__ == "TextLoader"
    assert psycopg_connect["params"]["prepare_threshold"] is None


@pytest.fixture
def get_client(mocker):
    return mocker.patch("clickhouse_connect.get_client")


@pytest.mark.parametrize(
    "fields, interface, port",
    [
        ({}, "http", 8123),
        ({"secure": True}, "https", 8443),
        ({"port": 8443}, "https", 8443),
        ({"port": 443}, "https", 443),
        ({"port": 8123}, "http", 8123),
        ({"port": 18443, "secure": True}, "https", 18443),
        ({"port": 18123}, "http", 18123),
        # A certificate authority to check the server by asks for TLS.
        ({"ssl": {"root_cert": CA}}, "https", 8443),
        ({"ssl": {"root_cert": CA}, "port": 18443}, "https", 18443),
    ],
)
def test_clickhouse_tls_follows_the_port_unless_set(get_client, fields, interface, port):
    ClickHouse(host="ch", **fields).connect()

    assert (get_client.call_args.kwargs["interface"], get_client.call_args.kwargs["port"]) == (interface, port)


@pytest.mark.parametrize(
    "fields, problem",
    [
        ({"port": 9000}, "native protocol.*port 8123"),
        ({"port": 9440}, "native protocol.*port 8443"),
        ({"port": 8443, "secure": False}, "turn secure on, or use port 8123"),
        ({"port": 8123, "secure": True}, "use port 8443"),
        ({"port": 8123, "ssl": {"root_cert": CA}}, "use port 8443"),
        ({"access_token": "jwt", "password": "pw", "secure": True}, "not both"),
        ({"access_token": "jwt"}, "only sent over TLS"),
        ({"ssh_tunnel": {"host": "bastion", "user": "codex"}}, "SSH tunnel"),
    ],
)
def test_clickhouse_refuses_settings_that_cannot_work(get_client, fields, problem):
    with pytest.raises(ConnectionError, match=problem):
        ClickHouse(host="ch", **fields).connect()
    assert not get_client.called


def test_clickhouse_signs_in_as_default_without_a_user(get_client):
    ClickHouse(host="ch").connect()

    params = get_client.call_args.kwargs
    assert params["username"] == "default"
    # The driver's own default stands for a password left unset.
    assert "password" not in params
    assert params["verify"] is True and params["ca_cert"] is None


def test_clickhouse_signs_in_with_an_access_token_over_tls(get_client):
    ClickHouse(host="ch", secure=True, access_token="jwt").connect()

    params = get_client.call_args.kwargs
    assert params["access_token"] == "jwt"
    assert "username" not in params and "password" not in params


def test_clickhouse_checks_the_server_by_a_certificate_authority_of_ones_own(get_client):
    ClickHouse(host="ch", secure=True, ssl=ClickHouseSSL(root_cert=CA)).connect()

    path = Path(get_client.call_args.kwargs["ca_cert"])
    assert path.read_text() == CA
    assert stat.S_IMODE(os.stat(path.parent).st_mode) == 0o700


def test_clickhouse_writes_its_certificate_authority_again_once_a_cleanup_took_it(get_client):
    connection = ClickHouse(host="ch", secure=True, ssl=ClickHouseSSL(root_cert=CA))
    connection.connect()
    shutil.rmtree(Path(get_client.call_args.kwargs["ca_cert"]).parent)

    connection.connect()

    path = Path(get_client.call_args.kwargs["ca_cert"])
    assert path.read_text() == CA
    assert stat.S_IMODE(os.stat(path.parent).st_mode) == 0o700


def test_clickhouse_can_skip_checking_the_certificate(get_client):
    ClickHouse(host="ch", secure=True, verify=False).connect()

    assert get_client.call_args.kwargs["verify"] is False


def test_clickhouse_names_a_certificate_it_could_not_verify(get_client):
    try:
        raise ssl.SSLCertVerificationError(1, "certificate verify failed")
    except ssl.SSLCertVerificationError as cause:
        cause.verify_message = "unable to get local issuer certificate"
        error = Exception("Error executing HTTP request")
        error.__cause__ = cause
    get_client.side_effect = error

    with pytest.raises(ConnectionError, match=r"certificate couldn't be verified \(unable to get local issuer"):
        ClickHouse(host="ch", secure=True).connect()


def test_clickhouse_keeps_its_password_out_of_validation_errors():
    with pytest.raises(ValidationError) as refused:
        ClickHouse(host="", password="s3cret-pw")
    assert "s3cret-pw" not in str(refused.value)


def test_bigquery_signed_in_uses_the_token_as_it_is(mocker):
    client = mocker.patch("google.cloud.bigquery.Client")

    BigQueryOAuth2(project="analytics", location="EU", access_token="ya29.token").connect()

    params = client.call_args.kwargs
    assert (params["project"], params["location"]) == ("analytics", "EU")
    credentials = params["credentials"]
    assert credentials.token == "ya29.token"
    # With no expiry google-auth never tries a refresh it has nothing for.
    assert credentials.expiry is None and credentials.valid


@pytest.mark.parametrize(
    "fields",
    [
        {"project": "", "access_token": "ya29.secret"},
        {"project": "analytics", "access_token": ""},
        {"project": "analytics", "access_token": "ya29.secret", "maximum_bytes_billed": 1},
    ],
)
def test_bigquery_signed_in_refuses_what_cannot_work_without_showing_the_token(fields):
    with pytest.raises(ValidationError) as refused:
        BigQueryOAuth2(**fields)
    assert "ya29.secret" not in str(refused.value)
