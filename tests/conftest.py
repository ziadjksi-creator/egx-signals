import pytest


@pytest.fixture(autouse=True)
def _no_issue_inbox(monkeypatch):
    """2.24.0: the owner's "[للفريق]" issues are read from GitHub on a live round; tests never touch the network
    (CI sets GITHUB_REPOSITORY, so without this the real repo's issues would leak into a test)."""
    from engine import shady_mind
    monkeypatch.setattr(shady_mind, "issue_inbox", lambda *a, **k: [])
