import json

from engine import shady_mind as sm


class _R:
    def __init__(self, b):
        self.b = b

    def read(self):
        return self.b


def test_issue_inbox_real(monkeypatch):
    real = sm.read_issues
    items = [
        {"number": 1, "title": "[للفريق] رد", "body": "[سليم @d1] موافق", "user": {"login": "Owner"}},
        {"number": 2, "title": "[للفريق] رد", "body": "[سليم @d1] مش موافق", "user": {"login": "stranger"}},
        {"number": 3, "title": "bug", "body": "x", "user": {"login": "owner"}},
        {"number": 4, "title": "[للفريق] رد", "body": "y", "user": {"login": "owner"}, "pull_request": {}},
        {"number": 5, "title": "[للفريق] [شادي] ذاكر التوزيعات", "body": "", "user": {"login": "owner"}},
    ]
    calls = []

    def fake(req, timeout=20):
        calls.append((req.get_method(), req.full_url))
        return _R(json.dumps(items).encode()) if req.get_method() == "GET" else _R(b"{}")
    monkeypatch.setattr(sm.urllib.request, "urlopen", fake)
    got = real("o/r", "owner", "tok")
    assert [m["id"] for m in got] == ["gh-1", "gh-5"]
    assert got[0]["text"] == "[سليم @d1] موافق" and got[1]["text"] == "[شادي] ذاكر التوزيعات"
    # each read issue gets a comment and is closed; nothing else is touched
    assert [c[0] for c in calls] == ["GET", "POST", "PATCH", "POST", "PATCH"]
    assert all("/issues/1" in u or "/issues/5" in u for m, u in calls[1:])
    assert real("o/r", "owner", "tok", close=False) and len(calls) == 6


def test_issue_inbox_without_a_repo_reads_nothing(monkeypatch):
    real = sm.read_issues
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)
    monkeypatch.delenv("GITHUB_REPOSITORY_OWNER", raising=False)
    assert real(repo="", owner="") == []
