import json

import pytest

from dynamiq.connections import Dynamiq
from dynamiq.storages.memory import (
    CompositeMemoryStore,
    DynamiqMemoryStore,
    MemoryChangedError,
    MemoryHit,
    MemoryLink,
    MemoryNote,
    MemoryStoreError,
)
from dynamiq.storages.memory.composite import normalize_path
from tests.unit.storages.memory.conftest import FakeMemoryStore


@pytest.fixture
def user():
    return FakeMemoryStore(description="What you learn about this user.")


@pytest.fixture
def team():
    return FakeMemoryStore(description="Conventions the whole team follows.")


@pytest.fixture
def store(user, team):
    return CompositeMemoryStore(routes={"user/": user, "team/": team})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("user/prefs.md", "user/prefs.md"),
        ("/user/prefs.md", "user/prefs.md"),
        ("./user/prefs.md", "user/prefs.md"),
        ("user//prefs.md", "user/prefs.md"),
        ("", ""),
        ("/", ""),
    ],
)
def test_normalize_path(raw, expected):
    assert normalize_path(raw) == expected


@pytest.mark.parametrize("prefix", ["team", "team/", "/team/"])
def test_route_prefixes_are_normalized(user, team, prefix):
    store = CompositeMemoryStore(routes={"user/": user, prefix: team})
    assert set(store.routes) == {"user/", "team/"}


def test_routes_are_required(user):
    with pytest.raises(ValueError):
        CompositeMemoryStore(routes={})


def test_an_empty_prefix_is_rejected(user):
    """There is no catch-all: every memory is addressed by a prefix."""
    with pytest.raises(ValueError):
        CompositeMemoryStore(routes={"": user})


def test_writes_land_in_the_routed_memory_without_the_prefix(store, user, team):
    """The prefix is a mount point, so the store holds the path *within* it."""
    store.write("user/prefs.md", "likes docstrings")
    store.write("team/naming.md", "zx_ prefix")

    assert user.read("prefs.md") == "likes docstrings"
    assert team.read("naming.md") == "zx_ prefix"


def test_paths_come_back_mounted(store):
    """A path from `list` or `write` must be readable as-is: the mount point is restored."""
    written = store.write("user/prefs.md", "likes docstrings")

    assert written.path == "user/prefs.md"
    assert [entry.path for entry in store.list()] == ["user/prefs.md"]
    assert store.read(written.path) == "likes docstrings"


def test_a_route_can_be_remounted_without_moving_anything(user, team):
    """Because the prefix is not part of the key, renaming a route keeps its memories reachable."""
    CompositeMemoryStore(routes={"user/": user, "team/": team}).write("user/prefs.md", "remembered")

    remounted = CompositeMemoryStore(routes={"personal/": user, "team/": team})

    assert remounted.read("personal/prefs.md") == "remembered"


def test_leading_slash_addresses_the_same_memory(store, user):
    store.write("/user/prefs.md", "remembered")

    assert user.read("prefs.md") == "remembered"
    assert store.read("user/prefs.md") == "remembered"


def test_longest_prefix_wins(user, team):
    deep = FakeMemoryStore()
    store = CompositeMemoryStore(routes={"team/": team, "team/private/": deep})

    store.write("team/naming.md", "shallow")
    store.write("team/private/pay.md", "deep")

    assert team.read("naming.md") == "shallow"
    assert deep.read("pay.md") == "deep"
    assert {entry.path for entry in store.list()} == {"team/naming.md", "team/private/pay.md"}


def test_an_unrouted_path_raises_and_names_the_valid_prefixes(store):
    """A catch-all would file a mistyped path somewhere plausible; this tells the agent where to go."""
    with pytest.raises(MemoryStoreError) as excinfo:
        store.write("notes.md", "x")

    message = str(excinfo.value)
    assert "team/" in message and "user/" in message


def test_delete_follows_the_route(store, user):
    store.write("user/prefs.md", "remembered")

    assert store.delete("user/prefs.md") is True
    assert store.delete("user/prefs.md") is False
    assert not user.list()


def test_list_without_a_prefix_merges_every_memory(store):
    store.write("user/prefs.md", "a")
    store.write("team/naming.md", "b")

    assert {entry.path for entry in store.list()} == {"user/prefs.md", "team/naming.md"}


def test_list_with_a_prefix_delegates(store):
    store.write("user/prefs.md", "a")
    store.write("team/naming.md", "b")

    assert [entry.path for entry in store.list("team/")] == ["team/naming.md"]


@pytest.mark.parametrize("prefix", ["team", "team/", "team/private", "team/private/"])
def test_list_inside_a_route_still_sees_nested_routes(team, prefix):
    """A path that routes to the nested memory must also be listed under it."""
    deep = FakeMemoryStore()
    store = CompositeMemoryStore(routes={"team/": team, "team/private/": deep})
    store.write("team/naming.md", "shallow")
    store.write("team/private/pay.md", "deep")

    listed = {entry.path for entry in store.list(prefix)}

    assert "team/private/pay.md" in listed


def test_list_only_exposes_entries_owned_by_their_mount():
    parent, child = FakeMemoryStore(), FakeMemoryStore()
    store = CompositeMemoryStore(routes={"notes/": parent, "notes/nested/": child})
    parent.write("nested/summary.md", "stale")
    parent.write("nested/old.md", "hidden by the child mount")
    parent.write("nested-other/keep.md", "visible")
    path = "notes/nested/summary.md"
    written = store.write(path, "current summary")

    entries = store.list("notes/")

    assert [(entry.path, entry.size) for entry in entries if entry.path == path] == [(path, written.size)]
    assert {entry.path for entry in entries} == {path, "notes/nested-other/keep.md"}


def test_search_only_exposes_hits_owned_by_their_mount():
    parent, child = FakeMemoryStore(), FakeMemoryStore()
    store = CompositeMemoryStore(routes={"notes/": parent, "notes/nested/": child})
    parent.write("nested/summary.md", "billing weekend stale")
    parent.write("nested/old.md", "billing weekend hidden")
    parent.write("nested-other/keep.md", "billing visible")
    path = "notes/nested/summary.md"
    written = store.write(path, "billing current")

    hits = store.search("billing weekend", prefix="notes/")

    sibling = "notes/nested-other/keep.md"
    assert [(hit.path, hit.score) for hit in hits] == [(sibling, 0.5), (path, 0.5)]
    assert hits[1].size == written.size
    assert [hit.path for hit in store.search("billing weekend", prefix="notes/", limit=1)] == [sibling]


def test_describe_namespaces_composes_the_routes(store):
    assert store.describe_namespaces() == {
        "user/": "What you learn about this user.",
        "team/": "Conventions the whole team follows.",
    }


def test_describe_namespaces_nests(user):
    """A composite inside a composite composes prefixes, because each store answers the same question."""
    inner = CompositeMemoryStore(routes={"private/": FakeMemoryStore(description="Sensitive team notes.")})
    store = CompositeMemoryStore(routes={"user/": user, "team/": inner})

    assert store.describe_namespaces() == {
        "user/": "What you learn about this user.",
        "team/private/": "Sensitive team notes.",
    }


def test_an_undescribed_memory_is_omitted(user):
    store = CompositeMemoryStore(routes={"user/": user, "scratch/": FakeMemoryStore()})

    assert store.describe_namespaces() == {"user/": "What you learn about this user."}


def test_type_is_package_path(store):
    assert store.type == "dynamiq.storages.memory.CompositeMemoryStore"


def test_to_dict_serializes_routes_and_hides_credentials(user):
    remote = DynamiqMemoryStore(
        connection=Dynamiq(url="https://api.example.ai/", api_key="secret-token"),
        memory_store_id="ms-123",
        user_id="u-42",
    )
    store = CompositeMemoryStore(routes={"user/": user, "team/": remote})

    data = store.to_dict()

    assert data["type"] == "dynamiq.storages.memory.CompositeMemoryStore"
    assert data["routes"]["team/"]["type"] == "dynamiq.storages.memory.DynamiqMemoryStore"
    assert "secret-token" not in json.dumps(data)


@pytest.mark.parametrize("duplicate", ["team", "/team/", "./team", "team//"])
def test_two_stores_over_one_prefix_are_refused(user, team, duplicate):
    """Spellings of one prefix collapse to a single mount, leaving a store unreachable."""
    with pytest.raises(ValueError) as excinfo:
        CompositeMemoryStore(routes={"team/": team, duplicate: user})

    assert "both mount at 'team/'" in str(excinfo.value)


def test_two_routes_over_one_store_are_refused(user):
    """After stripping they would map different agent paths onto the same key."""
    shared = FakeMemoryStore()

    with pytest.raises(ValueError) as excinfo:
        CompositeMemoryStore(routes={"team/": shared, "me/": shared})

    assert "same memory store" in str(excinfo.value)


def _remote(user_id, memory_store_id="ms-1", url="https://api.example.ai/"):
    return DynamiqMemoryStore(
        connection=Dynamiq(url=url, api_key="t"),
        memory_store_id=memory_store_id,
        user_id=user_id,
        description="d",
    )


def test_same_store_with_different_default_users_is_refused():
    """`user_id` is only a default -- the run overrides it, so both routes reach the same
    keys under the run's tenant while looking distinct to the guard."""
    with pytest.raises(ValueError) as excinfo:
        CompositeMemoryStore(routes={"user/": _remote("default-a"), "team/": _remote("default-b")})

    assert "same memory store" in str(excinfo.value)


def test_distinct_stores_are_still_allowed():
    """The stricter identity must not reject routes that address genuinely different data."""
    composite = CompositeMemoryStore(
        routes={"user/": _remote("a", memory_store_id="ms-1"), "team/": _remote("a", memory_store_id="ms-2")}
    )

    assert list(composite.routes) == ["user/", "team/"]


def test_same_id_on_a_different_deployment_is_allowed():
    composite = CompositeMemoryStore(
        routes={
            "user/": _remote("a", url="https://one.example.ai/"),
            "team/": _remote("a", url="https://two.example.ai/"),
        }
    )

    assert list(composite.routes) == ["user/", "team/"]


def test_search_merges_routes_and_mounts_paths():
    user, team = FakeMemoryStore(), FakeMemoryStore()
    user.write("oncall.md", "billing billing weekend")
    team.write("oncall.md", "billing rota")
    store = CompositeMemoryStore(routes={"user/": user, "team/": team})

    assert [hit.path for hit in store.search("billing weekend")] == ["user/oncall.md", "team/oncall.md"]
    assert [hit.path for hit in store.search("billing", prefix="team/")] == ["team/oncall.md"]


def test_search_keeps_each_route_order_among_equal_scores():
    class NewestFirst(FakeMemoryStore):
        def search(self, query, prefix="", limit=10, user_id=None):
            return [MemoryHit(path="zeta.md", score=1.0), MemoryHit(path="alpha.md", score=1.0)]

    store = CompositeMemoryStore(routes={"user/": NewestFirst(), "team/": FakeMemoryStore()})

    assert [hit.path for hit in store.search("billing")] == ["user/zeta.md", "user/alpha.md"]


def test_scope_of_names_the_route_holding_a_path(store):
    assert store.scope_of("team/playbook/refunds.md") == "team/"


def test_read_note_mounts_links_on_the_note_route():
    class Linked(FakeMemoryStore):
        def read_note(self, path, user_id=None):
            return MemoryNote(
                path=path,
                content=self.read(path),
                links=[MemoryLink(target="b", path="b.md"), MemoryLink(target="gone")],
                backlinks=["c.md"],
            )

    team = Linked()
    team.write("a.md", "see [[b]]")
    note = CompositeMemoryStore(routes={"user/": FakeMemoryStore(), "team/": team}).read_note("team/a.md")

    assert note.path == "team/a.md"
    assert [link.path for link in note.links] == ["team/b.md", None]
    assert note.backlinks == ["team/c.md"]


def test_write_if_unchanged_follows_the_route(store, team):
    store.write("team/oncall.md", "Marco covers weekends.")
    note = store.read_note("team/oncall.md")
    team.write("oncall.md", "Priya covers weekends.")

    with pytest.raises(MemoryChangedError):
        store.write_if_unchanged("team/oncall.md", "Ana covers weekends.", note.content_hash)

    fresh = store.read_note("team/oncall.md")
    entry = store.write_if_unchanged("team/oncall.md", "Ana covers weekends.", fresh.content_hash)
    assert entry.path == "team/oncall.md"
    assert team.read("oncall.md") == "Ana covers weekends."

    with pytest.raises(MemoryChangedError):
        store.write_if_unchanged("team/oncall.md", "Created over it.", None)
    assert (
        store.write_if_unchanged("team/escalation.md", "Escalate after 15 minutes.", None).path == "team/escalation.md"
    )


def test_search_widens_a_crowded_page_only_up_to_the_store_maximum():
    class CappedStore(FakeMemoryStore):
        def search(self, query, prefix="", limit=10, user_id=None):
            calls.append(limit)
            if limit > 50:
                raise MemoryStoreError("limit must be at most 50")
            return super().search(query, prefix, limit, user_id)

    calls = []
    parent, child = CappedStore(), FakeMemoryStore()
    store = CompositeMemoryStore(routes={"notes/": parent, "notes/nested/": child})
    for i in range(40):
        parent.write(f"nested/hidden-{i}.md", "billing weekend")
    parent.write("visible.md", "billing")

    hits = store.search("billing weekend", prefix="notes/", limit=8)

    assert calls == [8, 16, 32, 50]
    assert [hit.path for hit in hits] == ["notes/visible.md"]
