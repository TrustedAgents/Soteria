"""Where a host finds a provider's key, and what never reaches an error or a printout."""

import json
import os

import pytest

from soteria import settings
from soteria.settings import (
    Settings,
    SettingsError,
    api_key,
    connection,
    find_settings,
    load_settings,
)

SECRET = "sk-test-not-a-real-key"
OTHER = "sk-test-another-key"


def write(directory, data, mode=0o600):
    path = directory / ".soteria" / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    path.chmod(mode)
    return path


def providers(**entries):
    return {"providers": entries}


def test_the_key_is_taken_from_the_first_place_that_has_one(tmp_path):
    path = write(
        tmp_path, providers(openrouter={"api_key": SECRET, "api_key_env": "MY_ROUTER_KEY"})
    )
    # The settings file comes first: the variable its entry names, then its key.
    assert api_key("openrouter", path=path, environ={}) == SECRET
    standard = {"OPENROUTER_API_KEY": "from-standard-variable"}
    assert api_key("openrouter", path=path, environ=standard) == SECRET
    named = {**standard, "MY_ROUTER_KEY": "from-named-variable"}
    assert api_key("openrouter", path=path, environ=named) == "from-named-variable"
    assert api_key("openrouter", value="passed", path=path, environ=named) == "passed"
    # An empty variable or value counts as absent.
    assert api_key("openrouter", value="", path=path, environ={"MY_ROUTER_KEY": ""}) == SECRET
    # The provider's own variable serves when the file has nothing for it.
    assert api_key("portkey", path=path, environ={"PORTKEY_API_KEY": OTHER}) == OTHER


def test_a_key_in_the_environment_needs_no_settings_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    if find_settings(environ={}) is not None:
        pytest.skip("A settings file exists above the temporary directory")
    environ = {"OPEN_ROUTER_2_API_KEY": SECRET}
    assert settings.key_variable("open-router.2") == "OPEN_ROUTER_2_API_KEY"
    assert api_key("open-router.2", environ=environ) == SECRET


def test_the_nearest_settings_file_above_the_working_directory_is_used(tmp_path, monkeypatch):
    outer = write(tmp_path, providers(openrouter={"api_key": SECRET}))
    inner = tmp_path / "runs" / "one" / "source"
    inner.mkdir(parents=True)
    monkeypatch.chdir(inner)
    assert find_settings(environ={}) == outer
    assert api_key("openrouter", environ={}) == SECRET
    nearer = write(tmp_path / "runs", providers(openrouter={"api_key": OTHER}))
    assert find_settings(environ={}) == nearer
    assert api_key("openrouter", environ={}) == OTHER
    # A named file takes the place of the search.
    assert find_settings(environ={"SOTERIA_SETTINGS": str(outer)}) == outer
    assert api_key("openrouter", environ={"SOTERIA_SETTINGS": str(outer)}) == SECRET


def test_no_settings_file_is_an_empty_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    if find_settings(environ={}) is not None:
        pytest.skip("A settings file exists above the temporary directory")
    assert load_settings(environ={}) == Settings()
    with pytest.raises(SettingsError) as error:
        api_key("openrouter", environ={})
    assert str(error.value) == (
        "No API key for provider 'openrouter': add providers.openrouter.api_key to "
        ".soteria/settings.json, or set OPENROUTER_API_KEY"
    )


def test_a_missing_key_says_where_to_put_it_and_shows_no_other_key(tmp_path):
    path = write(tmp_path, providers(openai={"api_key": SECRET}, portkey={"api_key_env": "PK"}))
    with pytest.raises(SettingsError) as error:
        api_key("openrouter", path=path, environ={})
    assert "OPENROUTER_API_KEY" in str(error.value) and str(path) in str(error.value)
    with pytest.raises(SettingsError) as unset:
        api_key("portkey", path=path, environ={})
    assert "set PK" in str(unset.value)
    assert SECRET not in str(error.value) + str(unset.value)


def test_a_named_settings_file_must_exist_and_be_an_object(tmp_path):
    with pytest.raises(SettingsError, match="cannot read settings"):
        api_key("openrouter", path=tmp_path / "absent.json", environ={})
    with pytest.raises(SettingsError, match="cannot read settings"):
        load_settings(environ={"SOTERIA_SETTINGS": str(tmp_path / "absent.json")})
    for content in ([SECRET], {"providers": [SECRET]}, providers(openrouter=SECRET)):
        with pytest.raises(SettingsError, match="must be a") as error:
            api_key("openrouter", path=write(tmp_path, content), environ={})
        assert SECRET not in str(error.value)
    for entry in ({"api_key": 7}, {"api_key_env": ""}, {"api_key_env": [SECRET]}):
        with pytest.raises(SettingsError, match="must") as error:
            api_key("openrouter", path=write(tmp_path, providers(openrouter=entry)), environ={})
        assert SECRET not in str(error.value)


def test_a_malformed_file_is_reported_without_its_content(tmp_path):
    path = write(tmp_path, '{"providers": {"openrouter": {"api_key": "' + SECRET + '"}}')
    with pytest.raises(SettingsError) as error:
        api_key("openrouter", path=path, environ={})
    assert str(error.value) == f"{path}: not valid JSON (line 1)"
    # Nothing chained to the error carries the document either.
    assert error.value.__cause__ is None and error.value.__suppress_context__


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize("mode", [0o640, 0o604, 0o664, 0o660])
def test_a_key_is_not_taken_from_a_file_others_can_read(tmp_path, mode):
    path = write(tmp_path, providers(openrouter={"api_key": SECRET}), mode)
    with pytest.raises(SettingsError) as error:
        api_key("openrouter", path=path, environ={})
    assert f"chmod 600 {path}" in str(error.value) and SECRET not in str(error.value)
    # The exposed file is reported even when the environment has a key as well.
    with pytest.raises(SettingsError, match="chmod 600"):
        api_key("openrouter", path=path, environ={"OPENROUTER_API_KEY": OTHER})
    # A file that only names a variable holds no key and may be shared.
    shared = write(tmp_path / "shared", providers(openrouter={"api_key_env": "K"}), mode)
    assert api_key("openrouter", path=shared, environ={"K": OTHER}) == OTHER
    path.chmod(0o600)
    assert api_key("openrouter", path=path, environ={}) == SECRET


def test_settings_print_provider_names_and_never_values(tmp_path, capsys, monkeypatch):
    path = write(
        tmp_path,
        providers(openrouter={"api_key": SECRET}, openai={"api_key_env": "K"}, other={}),
    )
    loaded = load_settings(path)
    assert repr(loaded) == f"Settings(path='{path}', providers=['openai', 'openrouter', 'other'])"
    assert SECRET not in repr(loaded) + str(loaded)
    assert loaded.provider("openrouter")["api_key"] == SECRET
    assert loaded.provider("absent") == {}

    monkeypatch.chdir(tmp_path)
    for name in ("SOTERIA_SETTINGS", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "OTHER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("K", OTHER)
    assert settings.main([]) == 1  # ``other`` has no key.
    printed = capsys.readouterr().out
    assert printed.splitlines() == [
        f"settings file: {path}",
        "openai: key from environment variable K (providers.openai.api_key_env)",
        f"openrouter: key from providers.openrouter.api_key in {path}",
        "other: no key",
    ]
    assert settings.main(["openrouter"]) == 0
    assert SECRET not in printed + capsys.readouterr().out and OTHER not in printed
    path.chmod(0o644)
    assert settings.main(["openrouter"]) == 2
    assert capsys.readouterr().out.splitlines()[-1].startswith(f"error: {path} holds a key")


def test_the_airline_runner_takes_its_key_from_these_settings(tmp_path, monkeypatch):
    pytest.importorskip("tau2")
    from benchmarks.tau2_airline import run as runner

    path = write(
        tmp_path, providers(openrouter={"api_key": SECRET}, portkey={"api_key": "pk-test"})
    )
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("SOTERIA_SETTINGS", raising=False)
    assert runner.credentials(path).api_key == SECRET
    monkeypatch.chdir(tmp_path)
    assert runner.credentials().api_key == SECRET
    monkeypatch.setenv("OPENROUTER_API_KEY", OTHER)
    assert runner.credentials(path).api_key == SECRET  # The settings file comes first.
    assert runner.credentials(path, "portkey").api_key == "pk-test"
    assert not hasattr(runner, "DEFAULT_KEY_FILE")


def test_a_connection_carries_the_gateway_settings_of_the_entry(tmp_path):
    entry = {
        "api_key": SECRET,
        "base_url": "https://gateway.example/v1",
        "extra_headers": {"x-portkey-config": "pc-private-route"},
    }
    path = write(tmp_path, providers(portkey=entry, openrouter={"api_key": OTHER}))
    found = connection("portkey", path=path, environ={})
    assert (found.api_key, found.base_url) == (SECRET, "https://gateway.example/v1")
    assert found.headers == {"x-portkey-config": "pc-private-route"}
    assert repr(found) == "Connection(provider='portkey', base_url='https://gateway.example/v1')"
    plain = connection("openrouter", path=path, environ={})
    assert (plain.api_key, plain.base_url, plain.headers) == (OTHER, None, {})
    # A key the caller passes needs no settings file.
    passed = connection("portkey", value="passed", path=tmp_path / "absent.json", environ={})
    assert (passed.api_key, passed.base_url, passed.headers) == ("passed", None, {})
    for bad in ({"base_url": 7}, {"extra_headers": ["x"]}, {"extra_headers": {"x": 1}}):
        broken = write(tmp_path / "bad", providers(portkey={"api_key": SECRET, **bad}))
        with pytest.raises(SettingsError, match="must") as error:
            connection("portkey", path=broken, environ={})
        assert SECRET not in str(error.value)
