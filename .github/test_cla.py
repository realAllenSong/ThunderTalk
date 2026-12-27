"""cla.py against a GitHub that lives in memory.   python3 .github/test_cla.py"""
import base64
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cla

BOT, ANN, BEN, OWNER = ({"id": i, "login": n} for i, n in ((41898282, "github-actions[bot]"), (1, "ann"), (2, "ben"), (9, "realAllenSong")))


class Fake(cla.GitHub):
    def __init__(self, opener=ANN, commits=(ANN,), signed=None):
        self.pr = dict(number=5, user=opener, head={"sha": "abc"}, base={"repo": {"id": 77}})
        self.commits = [dict(author=c if isinstance(c, dict) else None, commit={"author": {"name": c if isinstance(c, str) else c["login"]}}) for c in commits]
        self.comments, self.statuses, self.writes, self.clash = [], [], [], None
        self.file = None if signed is None else {"signedContributors": signed}
        self.version, self.branch = 0, signed is not None

    def say(self, who, body):
        self.comments.append(dict(id=100 + len(self.comments), user=who, body=body, created_at="2026-12-27T00:00:00Z"))

    def call(self, method, path, body=None):
        path = path.split("?")[0]
        if method != "GET":
            self.writes.append((method, path))
        if path == "/pulls/5/commits":
            return self.commits
        if path == "/issues/5/comments":
            return self.comments if method == "GET" else self.say(BOT, body["body"])
        if path.startswith("/issues/comments/"):
            next(c for c in self.comments if c["id"] == int(path.rsplit("/", 1)[1]))["body"] = body["body"]
        elif path == "/commits/abc/status":
            return {"statuses": self.statuses[-1:]}
        elif path == "/statuses/abc":
            self.statuses.append(body)
        elif path == f"/contents/{cla.FILE}" and method == "GET":
            if self.file is None:
                raise cla.Failed(404, "Not Found")
            return {"content": base64.b64encode(json.dumps(self.file).encode()).decode(), "sha": str(self.version)}
        elif path == f"/contents/{cla.FILE}":
            if self.clash:
                self.file, self.clash, self.version = self.clash, None, self.version + 1
            if body.get("sha") != (None if self.file is None else str(self.version)):
                raise cla.Failed(409, "does not match")
            assert self.branch and body["branch"] == cla.BRANCH
            self.file, self.version = json.loads(base64.b64decode(body["content"])), self.version + 1
        elif path.startswith("/git/ref/heads/"):
            if not self.branch:
                raise cla.Failed(404, "Not Found")
        elif path in ("/git/trees", "/git/commits"):
            assert body.get("parents", []) == []
            return {"sha": "new"}
        elif path == "/git/refs":
            assert body == {"ref": f"refs/heads/{cla.BRANCH}", "sha": "new"}
            self.branch = True
        else:
            raise AssertionError((method, path))

    def look(self, dry=False):
        with contextlib.redirect_stdout(io.StringIO()):
            return cla.look_at(self, self.pr, "o/r", dry)

    def names(self):
        return [s["name"] for s in (self.file or {"signedContributors": []})["signedContributors"]]


class Signing(unittest.TestCase):
    def test_from_first_look_to_signed(self):
        g = Fake()
        self.assertFalse(g.look())
        self.assertEqual((g.statuses[-1]["state"], g.statuses[-1]["context"]), ("failure", "cla"))
        self.assertIn("@ann", g.comments[0]["body"])
        self.assertIn(cla.SENTENCE, g.comments[0]["body"])
        g.writes.clear()
        g.look()
        self.assertEqual(g.writes, [], "a second look changes nothing and does not ask twice")
        g.say(ANN, cla.SENTENCE)
        self.assertTrue(g.look())
        self.assertEqual(g.statuses[-1]["state"], "success")
        self.assertIn("All contributors have signed", g.comments[0]["body"])
        self.assertEqual(g.file["signedContributors"], [dict(name="ann", id=1, comment_id=101, created_at="2026-12-27T00:00:00Z", repoId=77, pullRequestNo=5)])

    def test_signed_before_or_the_owner_gets_no_comment(self):
        for g in (Fake(signed=[dict(name="old-name", id=1)]), Fake(OWNER, (OWNER,))):
            self.assertTrue(g.look())
            self.assertEqual((g.comments, g.statuses[-1]["state"]), ([], "success"))

    def test_only_the_person_can_sign_for_themselves(self):
        g = Fake()
        g.say(BEN, cla.SENTENCE)
        g.say(ANN, f"> {cla.SENTENCE}\n\nWhat does this mean?")
        g.say(ANN, f"Should I post '{cla.SENTENCE}'?")
        self.assertFalse(g.look())
        self.assertEqual(g.names(), [])
        g.say(ANN, "  i have read the CLA document and I hereby\nsign the CLA. ")
        self.assertTrue(g.look())
        self.assertEqual(g.names(), ["ann"])

    def test_every_author_has_to_sign(self):
        g = Fake(ANN, (ANN, BEN))
        g.say(ANN, cla.SENTENCE)
        self.assertFalse(g.look())
        self.assertEqual(g.names(), ["ann"])
        self.assertIn("@ben", g.comments[-1]["body"])
        self.assertNotIn("@ann", g.comments[-1]["body"])

    def test_commits_under_the_owners_name_do_not_help(self):
        self.assertFalse(Fake(ANN, (OWNER,)).look())

    def test_a_commit_of_no_account_is_not_waved_through(self):
        g = Fake(ANN, (ANN, "Some`one"), signed=[dict(name="ann", id=1)])
        self.assertFalse(g.look())
        self.assertIn("`Someone`", g.comments[0]["body"])

    def test_two_signing_at_once_are_both_kept(self):
        g = Fake(signed=[])
        g.say(ANN, cla.SENTENCE)
        g.clash = {"signedContributors": [dict(name="ben", id=2)]}
        cla.time.sleep = lambda s: None
        self.assertTrue(g.look())
        self.assertEqual(g.names(), ["ben", "ann"])

    def test_an_unreadable_signature_file_stops_instead_of_starting_over(self):
        g = Fake()
        real = g.call
        def call(method, path, body=None):
            if "/contents/" in path: raise cla.Failed(500, "oops")
            return real(method, path, body)
        g.call = call
        g.say(ANN, cla.SENTENCE)
        with self.assertRaises(cla.Failed):
            g.look()
        self.assertEqual(g.writes, [])

    def test_dry_run_writes_nothing(self):
        g = Fake()
        g.say(ANN, cla.SENTENCE)
        self.assertTrue(g.look(dry=True))
        self.assertEqual(g.writes, [])


if __name__ == "__main__":
    unittest.main()
